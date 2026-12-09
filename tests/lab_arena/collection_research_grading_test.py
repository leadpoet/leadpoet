"""Fresh native grading of collection research with the frozen Arena scorer."""

from __future__ import annotations

from copy import deepcopy
import io
import json
import os
from pathlib import Path
import tempfile
import threading
import time
from types import SimpleNamespace

import pytest

from lab_arena import (
    collection_research_grading as grading,
    contracts,
    output,
    runtime,
    scoring,
    service,
    shim,
)
from lab_arena.collection_research import receive, send
from lab_arena.collection_research_pool import training_status
from tests.lab_arena import test_lab_arena_broker as bt
from tests.lab_arena.collection_research_evidence_test import case as evidence_case

DIGEST = "sha256:" + "1" * 64
MODEL = "openai/gpt-4o-mini"
SCHEMA = "leadpoet.lab_arena.output.v6"
POLICY = scoring.build_scorer_policy(
    scoring_adapter_version="qualification_integrity_v2",
    judge_models={role: MODEL for role in scoring.DEFAULT_JUDGE_MODELS},
    judge_provider_routes={},
)
CONFIGURATION = {
    "integrity_policy": "arena_integrity_v1",
    "lease_ttl_seconds": 1500,
    "scoring_wall_clock_seconds": 900,
    "scoring_call_quotas": dict(contracts.SCORING_CALL_QUOTAS_PER_WORK_ITEM),
    "scorer_image_digest": DIGEST,
    "scorer_image_reference": "registry/scorer@" + DIGEST,
    "scorer_policy": POLICY,
}
EVALUATION_ICP = {
    "icp_id": "i-1",
    "prompt": "Find buyers",
    "industry": "Software",
    "employee_count": ["11-50"],
    "intent_signals": ["launched a product"],
    "intent_max_age_days": 30,
}
JUDGE_RESPONSE = {
    "id": "gen-1", "model": MODEL,
    "choices": [{"index": 0, "finish_reason": "stop",
                 "message": {"role": "assistant", "content": "match"}}],
    "usage": {"prompt_tokens": 10, "completion_tokens": 5, "cost": 0.00002},
}
MATCHED = {"identity": "match", "employee_size": "match", "industry": "match"}


def judge_frame(company, sequence=0):
    """A judge request that, like the scorer's, names the company it judges."""
    text = "Judge %s (%s)." % (company["company_name"], company["company_website"])
    return {
        "operation_id": "openrouter.chat", "action_sequence": sequence, "timeout_ms": 60000,
        "parameters": {"model": MODEL, "messages": [{"role": "user", "content": text}], "max_tokens": 64},
    }


def grading_case(*, labels=None):
    return {
        "icp": {"output_schema_version": SCHEMA},
        "labels": labels or {},
        "split": "train",
        "evaluation_date": "2026-11-23",
        "reference": {
            "run_id": "historic-run", "scorer_image_digest": DIGEST,
            "scorer_policy_hash": contracts.document_hash(POLICY),
        },
        "grading": {
            "configuration": deepcopy(CONFIGURATION),
            "evaluation_icp": deepcopy(EVALUATION_ICP),
            "network_name": "finney",
        },
    }


def companies(count=1, **changes):
    base = evidence_case()[1]
    return output.validate_companies(
        [{**base, "company_name": f"Acme {i}", "company_website": f"https://acme{i}.com/",
          "company_linkedin": f"https://www.linkedin.com/company/acme{i}/", **changes}
         for i in range(count)],
        schema_version=SCHEMA,
    )


def breakdown(index, *, qualified=False, fit="match", failure_class=None, duplicate=False, reason="",
              dims=None, evidence=True, site=None):
    """A scorer breakdown; by default it retains the source proof the exporter requires."""
    receipt = {"gate": "company_fit", "decision": fit}
    if failure_class:
        receipt["failure_class"] = failure_class
    item = {
        "company_index": index, "final_score": 80.0 if qualified else 0.0,
        "company_identity_key": f"domain:acme{index}.com",
        "company_identity_alias_keys": [f"domain:acme{index}.com"],
        "company_qualified": qualified, "duplicate_company": duplicate,
        "failure_reason": reason, "verifier_gate_receipts": [receipt],
        "intent_signals_detail": [],
    }
    if evidence:
        site = site or f"https://acme{index}.com/"
        receipt["company_fit_dimensions"] = dict(dims or MATCHED)
        receipt["dimension_evidence"] = {
            "identity": {"web_identity_receipt": {
                "decision": "match", "evidence_source": "company_web_reverification",
                "observed_name": f"Acme {index}", "observed_domain": f"acme{index}.com",
                "observed_linkedin_slug": f"acme{index}"}},
            "employee_size": {"web_evidence": {"url": site + "about", "quote": "11-50 employees"}},
            "industry": {"web_evidence": {"url": site, "quote": "Acme supplies software."}},
        }
        item["intent_signals_detail"] = [{
            "matched_icp_signal": 0,
            "judge_verdict": {"decision": "match", "verification_trace": {"verified_source_context": [
                {"url": site + "news/launch", "text": "Acme launched Atlas."}]}},
        }]
    return item


def grade_document(lease, breakdowns):
    return scoring.build_scoring_output(lease["scored_run_id"], breakdowns)


def fake_broker(budget=grading.DEFAULT_BUDGET_MICROUSD, responses=None, calls=1):
    def build(lease, configuration):
        return grading.PlatformGradeBroker(
            lease, configuration, keys=bt.HOST_KEYS, price_table=bt.price_table(),
            transport=bt.FakeTransport(responses or [(200, JUDGE_RESPONSE)] * calls),
            budget_microusd=budget,
        )
    return build


def scripted_channel(*events):
    """A worker that already answered: its frames are queued on the reader."""
    reader, writer = io.BytesIO(), io.BytesIO()
    for event in events:
        send(reader, event)
    reader.seek(0)
    return reader, writer


def graded(delivered, breakdowns, *, judged=None, case=None, budget=grading.DEFAULT_BUDGET_MICROUSD):
    """Relay one judge call per judged company, then the scorer output."""
    case = case or grading_case()
    judged = range(len(delivered)) if judged is None else judged
    lease = grading.build_grade_lease(case, delivered, job_id="job-1")
    frames = [{"type": "grade_provider", "frame": judge_frame(delivered[i], n)} for n, i in enumerate(judged)]
    channel = scripted_channel(*frames, {"type": "grade_result", "document": grade_document(lease, breakdowns)})
    checked, record = grading.run_grade(case, delivered, channel, job_id="job-1",
                                        broker_factory=fake_broker(budget, calls=max(1, len(frames))))
    return checked, record, channel, lease


def _status(checked):
    return training_status(dict(checked["checks"], answered=True, shape=True, privacy=True,
                                training_split=True, complete_authorized_research_capture=True))


# -- lease --------------------------------------------------------------------


def test_grade_lease_uses_the_same_frozen_fields_as_arena_score_claims():
    case, delivered = grading_case(), companies(2)
    lease = grading.build_grade_lease(case, delivered, job_id="job-1")
    # handle_claim builds its lease from these same two helpers.
    expected = service.frozen_lease_policy_fields(CONFIGURATION, kind="score", capture_configuration={})
    assert {k: lease[k] for k in expected} == expected
    assert lease["icp"] == service.lease_icp(EVALUATION_ICP, CONFIGURATION)
    assert lease["kind"] == "score" and lease["scorer_policy"] == POLICY
    assert lease["scored_run_id"] == "research-grade:job-1"
    assert lease["scored_output"] == {"companies": delivered}
    assert lease["evaluation_date"] == "2026-11-23"
    assert "company_judgment_cache" not in lease  # This policy has no company judgment cache.


@pytest.mark.parametrize("field,value", [
    ("scorer_policy_hash", "sha256:" + "2" * 64), ("scorer_image_digest", "sha256:" + "3" * 64)])
def test_grade_lease_refuses_a_scorer_that_differs_from_the_index(field, value):
    case = grading_case()
    case["reference"][field] = value
    with pytest.raises(grading.GradeUnavailable, match="frozen_scorer_mismatch"):
        grading.build_grade_lease(case, companies(), job_id="job-1")


def test_grade_lease_builds_research_scoped_company_judgment_misses():
    case = grading_case()
    policy = scoring.build_scorer_policy(
        scoring_adapter_version="qualification_integrity_v2", company_quality=True,
        judge_models={role: MODEL for role in scoring.DEFAULT_JUDGE_MODELS}, judge_provider_routes={})
    case["grading"]["configuration"].update(scorer_policy=policy, company_quality_policy="company_quality_v1")
    case["reference"]["scorer_policy_hash"] = contracts.document_hash(policy)
    lease = grading.build_grade_lease(case, companies(2), job_id="job-1")
    misses = lease["company_judgment_cache"]["misses"]
    assert lease["company_judgment_cache"]["hits"] == []
    assert [m["company_index"] for m in misses] == [0, 1]
    assert all(m["authority_slot"] == 0 for m in misses)


# -- validation ---------------------------------------------------------------


def test_validation_refuses_unbound_or_tampered_output():
    case, delivered = grading_case(), companies(2)
    lease = grading.build_grade_lease(case, delivered, job_id="job-1")
    good = grade_document(lease, [breakdown(0, qualified=True), breakdown(1, fit="mismatch")])
    assert grading.validate_grade_output(lease, case, delivered, good)["scored_run_id"] == lease["scored_run_id"]
    other = dict(good, scored_run_id="research-grade:other")
    with pytest.raises(grading.GradeUnavailable, match="grade_output_unbound"):
        grading.validate_grade_output(lease, case, delivered, other)
    tampered = deepcopy(good)
    tampered["breakdowns"][0]["company_index"] = 7
    with pytest.raises(grading.GradeUnavailable, match="grade_breakdowns"):
        grading.validate_grade_output(lease, case, delivered, tampered)
    with pytest.raises(grading.GradeUnavailable, match="grade_output_invalid"):
        grading.validate_grade_output(lease, case, delivered, {"breakdowns": []})


# -- class mapping ------------------------------------------------------------


MISMATCHED = dict(MATCHED, industry="mismatch")
UNAVAILABLE = dict(MATCHED, industry="unavailable")


@pytest.mark.parametrize("item,label,status", [
    (dict(qualified=True), "qualified", "accepted"),
    (dict(fit="mismatch", dims=MISMATCHED), "wrong_fit", "code_rejected"),
    (dict(fit="unavailable", failure_class="insufficient_fit_evidence", dims=UNAVAILABLE),
     "insufficient_evidence", "code_rejected"),
    (dict(fit="unavailable", failure_class="model_contract_incompatible"), "invalid_submission", "code_rejected"),
    (dict(reason="company_linkedin_required_or_invalid"), "invalid_submission", "code_rejected"),
    (dict(fit="unavailable"), "provider_error", None),
    (dict(fit="unavailable", failure_class="company_verification_exhausted"), "provider_error", None),
])
def test_native_classes_map_to_training_status(item, label, status):
    checked, record, _, _ = graded(companies(), [breakdown(0, **item)])
    classes = record["classes"]
    assert classes[0]["class"] == label
    assert classes[0]["covered"] is (status is not None)
    assert checked["checks"]["native_coverage"] is (status is not None)
    assert _status(checked) == status


def scorer_duplicate(index, of):
    """The real scorer's pre-provider duplicate: no evidence and no judge call."""
    from qualification.scoring import competition

    duplicate = competition._model_contract_incompatible_breakdown()
    duplicate.update({
        "failure_reason": "Duplicate company identity", "company_index": index,
        "company_identity_key": f"domain:acme{of}.com", "company_identity_alias_keys": [f"domain:acme{index}.com"],
        "company_qualified": False, "duplicate_company": True,
    })
    return duplicate


def scorer_contract_reject(index):
    """The real scorer's pre-provider model-contract rejection."""
    from qualification.scoring import competition

    reject = competition._model_contract_incompatible_breakdown()
    reject.update({"company_index": index, "company_identity_key": f"domain:acme{index}.com",
                   "company_identity_alias_keys": [f"domain:acme{index}.com"], "company_qualified": False,
                   "duplicate_company": False})
    return reject


def _true_duplicate_pair():
    """Two submissions of one company: the same registrable domain and normalized name."""
    first = companies()[0]
    return [first, dict(first, company_name="Acme 0, Inc.", company_website="https://www.acme0.com/about")]


def test_duplicate_company_is_a_determination_and_rejected():
    # Only the first company is judged; the scorer flags the duplicate before any call.
    checked, record, _, _ = graded(_true_duplicate_pair(), [breakdown(0, qualified=True), scorer_duplicate(1, of=0)],
                                   judged=[0])
    first, second = record["classes"]
    assert (first["class"], first["covered"]) == ("qualified", True)
    assert (second["class"], second["covered"]) == ("duplicate", True)
    assert "evidence_gap" not in second and "judge_binding" not in second
    assert _status(checked) == "code_rejected"


def test_a_duplicate_the_gateway_cannot_reproduce_needs_its_own_judge_call():
    # Two different companies: the second is not a duplicate of the first.
    checked, record, _, _ = graded(companies(2), [breakdown(0, qualified=True), scorer_duplicate(1, of=0)],
                                   judged=[0])
    first, second = record["classes"]
    assert first["covered"]
    assert (second["class"], second["covered"], second["judge_binding"]) == (
        "duplicate", False, "no_relayed_judge_call")
    assert _status(checked) is None


def test_a_bare_grade_of_duplicates_is_unverified():
    # No provider call at all: nothing reserved the identity, so nothing is a duplicate.
    checked, record, _, _ = graded(_true_duplicate_pair(), [scorer_duplicate(0, of=0), scorer_duplicate(1, of=0)],
                                   judged=[])
    assert [(c["class"], c["covered"]) for c in record["classes"]] == [("duplicate", False)] * 2
    assert record["ledger"]["calls"] == [] and _status(checked) is None


def test_the_gateway_duplicate_rule_needs_an_earlier_judged_company_that_reserved_the_identity():
    delivered = _true_duplicate_pair()
    reserved = breakdown(0, qualified=True)
    prior = {"company_index": 0, "class": "qualified", "judge_calls": ["call-1"]}
    duplicate = {"company_index": 1, "class": "duplicate"}

    def reproduced(prior_item, judgment, pair=delivered):
        return grading._duplicate_reproduced(duplicate["company_index"], pair, {0: judgment}, [prior_item])

    assert reproduced(prior, reserved)
    assert not reproduced(dict(prior, judge_calls=[]), reserved)
    assert not reproduced(prior, breakdown(0, fit="mismatch", dims=MISMATCHED))
    assert not reproduced(prior, breakdown(0, qualified=True, duplicate=True))
    paragraph_failed = breakdown(0, qualified=True)
    paragraph_failed["verifier_gate_receipts"].append({"gate": "intent_details", "decision": "mismatch"})
    assert not reproduced(prior, paragraph_failed)
    assert not reproduced(prior, reserved, pair=companies(2))
    # Only an earlier company can reserve the identity.
    assert not grading._duplicate_reproduced(0, delivered, {1: reserved}, [dict(prior, company_index=1)])


def test_pre_provider_claim_rejection_is_covered_without_a_judge_call():
    delivered = companies(1, company_linkedin="https://example.com/acme")
    reject = dict(scorer_contract_reject(0), failure_reason="company_linkedin_required_or_invalid")
    checked, record, _, _ = graded(delivered, [reject], judged=[])
    assert (record["classes"][0]["class"], record["classes"][0]["covered"]) == ("invalid_submission", True)
    assert record["ledger"]["calls"] == []
    assert _status(checked) == "code_rejected"


def test_a_claim_code_the_gateway_cannot_reproduce_is_unverified():
    # Valid LinkedIn pages: the scorer never returns this claim code for them.
    checked, record, _, _ = graded(companies(2), [
        breakdown(i, reason="company_linkedin_required_or_invalid", evidence=False) for i in range(2)], judged=[])
    assert [(c["class"], c["covered"], c["judge_binding"]) for c in record["classes"]] == [
        ("invalid_submission", False, "no_relayed_judge_call")] * 2
    assert _status(checked) is None


def test_a_model_contract_rejection_without_a_judge_call_is_unverified():
    # The gateway does not recompute the model contract, so it needs the judge binding.
    checked, record, _, _ = graded(companies(), [scorer_contract_reject(0)], judged=[])
    assert (record["classes"][0]["class"], record["classes"][0]["covered"]) == ("invalid_submission", False)
    assert _status(checked) is None


def test_a_grade_where_every_size_band_is_outside_the_icp_is_rejected():
    delivered = companies(3, employee_count="1,001-5,000")
    checked, record, _, _ = graded(delivered, [], judged=[])
    assert [(c["class"], c["covered"]) for c in record["classes"]] == [("size_outside_icp", True)] * 3
    assert _status(checked) == "code_rejected"


def test_size_band_outside_icp_is_rejected_but_unknown_size_is_unverified():
    # A judged neighbour keeps the grade backed by a settled judge call.
    delivered = companies(2)
    delivered[1] = dict(delivered[1], employee_count="1,001-5,000")
    checked, record, _, _ = graded(delivered, [breakdown(0, fit="mismatch", dims=MISMATCHED)], judged=[0])
    assert (record["classes"][1]["class"], record["classes"][1]["covered"]) == ("size_outside_icp", True)
    assert _status(checked) == "code_rejected"
    unknown = companies(2)
    unknown[1] = dict(unknown[1], employee_count="")
    checked, record, _, _ = graded(unknown, [breakdown(0, qualified=True)], judged=[0])
    assert (record["classes"][1]["class"], record["classes"][1]["sub_reason"], record["classes"][1]["covered"]) == (
        "bucket_skipped", "employee_size_unknown", False)
    assert _status(checked) is None


def test_a_qualified_verdict_without_retained_source_proof_is_not_covered():
    checked, record, _, _ = graded(companies(), [breakdown(0, qualified=True, evidence=False)])
    assert record["classes"][0]["evidence_gap"] == "missing_retained_source_evidence"
    assert not record["classes"][0]["covered"] and _status(checked) is None


def _structured_size_wrong_fit():
    """Live shape (Happy Money): LinkedIn band from harvestapi contradicts the ICP size."""
    item = breakdown(0, fit="mismatch", dims=dict(MATCHED, employee_size="mismatch"))
    item["verifier_gate_receipts"][0]["dimension_evidence"]["employee_size"] = {"web_evidence": {
        "employee_count": "51-200", "provider": "harvestapi_get_company", "source_field": "employeeCountRange",
        "url": "https://www.linkedin.com/company/acme0/", "website": "https://acme0.com/"}}
    return item


def _unquoted_fit_gap():
    """Live shape (Figure, Prosper): the judge found too little fit evidence to quote."""
    item = breakdown(0, fit="unavailable", failure_class="insufficient_fit_evidence", dims=UNAVAILABLE)
    del item["verifier_gate_receipts"][0]["dimension_evidence"]["industry"]
    return item


@pytest.mark.parametrize("item,label,gap", [
    (_structured_size_wrong_fit(), "wrong_fit", "missing_wrong_fit_source_evidence"),
    (_unquoted_fit_gap(), "insufficient_evidence", "missing_fit_gap_source_evidence"),
    (breakdown(0, fit="mismatch", dims=MISMATCHED, evidence=False), "wrong_fit",
     "missing_retained_source_evidence"),
])
def test_judge_bound_negative_verdicts_are_covered_and_keep_their_evidence_note(item, label, gap):
    checked, record, _, _ = graded(companies(), [item])
    graded_class = record["classes"][0]
    assert (graded_class["class"], graded_class["evidence_gap"], graded_class["covered"]) == (label, gap, True)
    assert graded_class["judge_calls"]
    assert _status(checked) == "code_rejected"


def test_an_unbound_negative_verdict_is_still_not_covered():
    checked, record, _, _ = graded(companies(), [_structured_size_wrong_fit()], judged=[])
    assert not record["classes"][0]["covered"] and _status(checked) is None


def test_qualified_without_a_primary_signal_page_excerpt_is_not_covered():
    item = breakdown(0, qualified=True)
    item["intent_signals_detail"] = []
    checked, record, _, _ = graded(companies(), [item])
    assert record["classes"][0]["evidence_gap"] == "missing_primary_signal_source_evidence"
    assert _status(checked) is None


def test_new_company_with_no_historical_label_can_be_accepted():
    case = grading_case(labels={contracts.document_hash({"company_name": "Old"}): {"class": "qualified"}})
    delivered = companies(1, company_name="Brand New Co")
    checked, record, _, _ = graded(delivered, [breakdown(0, qualified=True)], case=case)
    assert record["classes"][0]["class"] == "qualified" and "error" not in record
    assert _status(checked) == "accepted"
    assert json.loads(checked["reference_answer"]) == [
        {"company": "Brand New Co", "class": "qualified", "sub_reason": None}]


# -- judge-call binding -------------------------------------------------------


def test_a_bare_grade_result_without_relayed_judge_calls_covers_nothing():
    checked, record, _, _ = graded(companies(), [breakdown(0, qualified=True)], judged=[])
    assert record["classes"][0]["judge_binding"] == "no_relayed_judge_call"
    assert record["ledger"]["calls"] == []
    assert _status(checked) is None


def test_each_covered_company_needs_its_own_settled_judge_call():
    delivered = companies(2)
    checked, record, _, _ = graded(delivered, [breakdown(0, qualified=True), breakdown(1, qualified=True)],
                                   judged=[0])
    first, second = record["classes"]
    assert first["covered"] and len(first["judge_calls"]) == 1
    assert not second["covered"] and second["judge_binding"] == "no_relayed_judge_call"
    assert _status(checked) is None


def _transcript(company_text, *, status=200, body="e30=", state="settled", model=MODEL):
    request = {"operation_id": "openrouter.chat", "action_sequence": 0, "timeout_ms": 60000,
               "parameters": {"model": model, "messages": [{"role": "user", "content": company_text}]}}
    result = {"status": status, "headers": {}, "body_b64": body, "call": {"call_identity": "call-1"}}
    events = [{"kind": "grade_provider_request", "data": request},
              {"kind": "grade_provider_result", "data": result}]
    ledger = {"calls": [{"call_identity": "call-1", "provider": "openrouter", "state": state}]}
    return events, ledger


@pytest.mark.parametrize("text,state,status,body,model,backed", [
    ("Judge Acme 0 (https://acme0.com/).", "settled", 200, "e30=", MODEL, True),
    # OpenRouter's delayed generation cost leaves a judged call uncertain.
    ("Judge Acme 0.", "uncertain", 200, "e30=", MODEL, True),
    # The scorer's normalized name, without the legal suffix.
    ("Review the company ACME 0 for fit.", "settled", 200, "e30=", MODEL, True),
    ("Website: acme0.com", "settled", 200, "e30=", MODEL, True),
    ("Judge Acme 0.", "refused", 200, "e30=", MODEL, False),
    ("Judge Acme 0.", "recovered", 200, "e30=", MODEL, False),
    ("Judge Acme 0.", "settled", 500, "e30=", MODEL, False),
    ("Judge Acme 0.", "settled", 200, "", MODEL, False),
    ("Judge Acme 0.", "settled", 200, "e30=", "other/model", False),
    ("Judge another company.", "settled", 200, "e30=", MODEL, False),
])
def test_judge_binding_needs_a_relayed_answered_judge_call_naming_the_company(text, state, status, body, model,
                                                                               backed):
    delivered = companies(1, company_name="Acme 0, Inc.")
    classes = [{"company_index": 0, "class": "qualified", "covered": True}]
    events, ledger = _transcript(text, status=status, body=body, state=state, model=model)
    bound = grading.bind_judge_calls(grading_case(), delivered, classes, events, ledger)
    assert bound[0]["covered"] is backed
    assert bound[0]["judge_calls"] == (["call-1"] if backed else [])


def test_an_unsettled_judge_call_does_not_back_a_verdict():
    case, delivered = grading_case(), companies()
    lease = grading.build_grade_lease(case, delivered, job_id="job-1")
    channel = scripted_channel(
        {"type": "grade_provider", "frame": judge_frame(delivered[0])},
        {"type": "grade_result", "document": grade_document(lease, [breakdown(0, qualified=True)])})
    checked, record = grading.run_grade(case, delivered, channel, job_id="job-1",
                                        broker_factory=fake_broker(responses=[(500, {"error": "x"})]))
    assert not record["classes"][0]["covered"] and _status(checked) is None


# -- relay, quotas, budget and failure ----------------------------------------


def test_relayed_grade_calls_are_platform_funded_and_ledgered():
    checked, record, channel, lease = graded(companies(), [breakdown(0, qualified=True)])
    assert _status(checked) == "accepted"
    ledger = record["ledger"]
    assert ledger["funding_source"] == "host" and ledger["committed_microusd"] == 20
    assert ledger["scoring_call_quotas"] == CONFIGURATION["scoring_call_quotas"]
    assert [e["entry_kind"] for e in ledger["entries"]] == ["reservation", "dispatch", "settlement"]
    channel[1].seek(0)
    start, answer = receive(channel[1]), receive(channel[1])
    assert start == {"type": "grade_start", "lease": lease}
    assert answer["type"] == "grade_provider_result"
    assert answer["document"]["call"]["funding_source"] == "host"
    text = json.dumps(record)
    assert bt.HOST_KEYS["openrouter"] not in text and "Bearer" not in text


def _replay(ledger, provider, operation, reserved, actual, count, start):
    """Reserve, dispatch and settle calls one after another, as a scorer does."""
    for n in range(count):
        identity = "sha256:%064x" % (start + n)
        args = dict(run_id="run", lease_token_hash="token", call_identity=identity)
        state = ledger.reserve_call(**args, operation_id=operation, provider=provider, funding_source="host",
                                    amount_microusd=reserved, call_doc={})
        if state["status"] != "reserved":
            return state
        ledger.mark_dispatched(**args)
        ledger.settle_call(**args, actual_microusd=actual, terminal_response={"status": 200})
    return {"status": "settled"}


def test_live_size_reservations_for_five_companies_fit_the_runaway_cap():
    """The live proof's call mix: ~0.46 USD judge and ~0.62 USD search reservations."""
    ledger = grading.GraderLedger(run_id="run", lease_token_hash="token",
                                  budget_microusd=grading.DEFAULT_BUDGET_MICROUSD,
                                  quotas=CONFIGURATION["scoring_call_quotas"])
    for provider, operation, reserved, actual, count, start in (
            ("openrouter", "openrouter.chat", 457_000, 23_681, 22, 0),
            ("deepline", "exa.search", 620_000, 10_000, 8, 100),
            ("deepline", "exa.contents", 457_000, 2_000, 4, 200),
            ("scrapingdog", "scrapingdog.scrape", 5_000, 250, 13, 300)):
        assert _replay(ledger, provider, operation, reserved, actual, count, start)["status"] == "settled"
    document = ledger.document()
    assert not document["budget_exhausted"] and not document["quota_exhausted"]
    assert document["settled_microusd"] == 22 * 23_681 + 8 * 10_000 + 4 * 2_000 + 13 * 250
    assert all(e["entry_kind"] != "refusal" for e in document["entries"])


# The frozen research round (arena-2026-11-05): budget-only Deepline.
FROZEN_ROUND = {
    "scoring_call_quotas": {"deepline": 0, "openrouter": 2000, "scrapingdog": 2000},
    "scoring_cap_microusd": 50_000_000,
    "sourcing_cost_eligibility_policy": contracts.FLAT_PER_ICP_SUCCESSFUL_CALLS_COST_POLICY,
    "deepline_catalog": {"frozen": True},
}


def _frozen_ledger(ceiling=grading.DEFAULT_BUDGET_MICROUSD):
    return grading.GraderLedger(run_id="run", lease_token_hash="token",
                                budget_microusd=grading.grade_cap(FROZEN_ROUND, ceiling),
                                quotas=grading.scoring_call_quotas(FROZEN_ROUND))


def test_frozen_round_budget_only_deepline_admits_live_size_calls_for_five_companies():
    assert FROZEN_ROUND["sourcing_cost_eligibility_policy"] == "successful_calls_flat_per_icp_v1"
    assert grading.scoring_call_quotas(FROZEN_ROUND) == {"scrapingdog": 2000, "deepline": None, "openrouter": 2000}
    ledger = _frozen_ledger()
    assert ledger.budget_microusd == 10_000_000  # min(platform ceiling, 50 USD scoring cap)
    start = 0
    for _company in range(5):
        for provider, operation, reserved, actual, count in (
                ("openrouter", "openrouter.chat", 457_000, 23_681, 5),
                ("deepline", "exa.search", 620_000, 10_000, 2),
                ("deepline", "exa.contents", 620_000, 2_000, 1),
                ("deepline", "deepline.execute", 620_000, 5_000, 1),
                ("scrapingdog", "scrapingdog.scrape", 5_000, 250, 3)):
            assert _replay(ledger, provider, operation, reserved, actual, count, start)["status"] == "settled"
            start += count
    document = ledger.document()
    assert not document["budget_exhausted"] and not document["quota_exhausted"]
    assert sum(1 for c in document["calls"] if c["provider"] == "deepline" and c["state"] == "settled") == 20
    assert document["settled_microusd"] == 5 * (5 * 23_681 + 2 * 10_000 + 2_000 + 5_000 + 3 * 250)
    snapshot = ledger.run_quota_snapshot("run", "token")["providers"]["deepline"]
    assert snapshot == {"limit": 0, "used": 20, "remaining": None, "inflight": 0}


def test_frozen_round_deepline_spend_hits_the_dollar_cap_and_fails_closed():
    ledger = _frozen_ledger()
    # Expensive Deepline results: 620,000 reserved and settled for each call.
    state = _replay(ledger, "deepline", "exa.search", 620_000, 620_000, 100, 0)
    assert state["status"] == "refused" and state["reason"] == "provider_cost_cap"
    document = ledger.document()
    assert document["budget_exhausted"] and document["settled_microusd"] <= 10_000_000
    assert sum(1 for c in document["calls"] if c["state"] == "settled") == 16  # 16 * 0.62 + 0.62 > 10 USD
    # run_grade turns an exhausted cap into an unverified job.
    case = grading_case()
    case["grading"]["configuration"].update(FROZEN_ROUND)
    checked, record, _, _ = graded(companies(), [breakdown(0, qualified=True)], case=case, budget=1)
    assert record["error"] == "grade_budget_exhausted" and _status(checked) is None


def test_grade_cap_takes_the_lower_of_platform_ceiling_and_round_scoring_cap():
    assert grading.grade_cap(FROZEN_ROUND, 10_000_000) == 10_000_000
    assert grading.grade_cap(FROZEN_ROUND, 20_000_000) == 20_000_000  # env override, under 50 USD
    assert grading.grade_cap(dict(FROZEN_ROUND, scoring_cap_microusd=2_000_000), 10_000_000) == 2_000_000
    assert grading.grade_cap({}, 10_000_000) == 10_000_000


def test_zero_deepline_quota_without_budget_only_terms_fails_closed():
    for missing in ("deepline_catalog", "sourcing_cost_eligibility_policy"):
        config = {k: v for k, v in FROZEN_ROUND.items() if k != missing}
        with pytest.raises(grading.GradeUnavailable, match="grade_quota_missing"):
            grading.scoring_call_quotas(config)


def test_provider_call_quota_mirrors_the_frozen_score_run_and_fails_closed():
    quotas = dict(CONFIGURATION["scoring_call_quotas"], openrouter=2)
    ledger = grading.GraderLedger(run_id="run", lease_token_hash="token", budget_microusd=10_000_000,
                                  quotas=quotas)
    refused = _replay(ledger, "openrouter", "openrouter.chat", 1_000, 10, 3, 0)
    assert refused == {"status": "refused", "idempotent": False, "reason": "per_icp_quota",
                       "call_identity": "sha256:%064x" % 2}
    snapshot = ledger.run_quota_snapshot("run", "token")["providers"]["openrouter"]
    assert snapshot == {"limit": 2, "used": 2, "remaining": 0, "inflight": 0}
    case = grading_case()
    case["grading"]["configuration"]["scoring_call_quotas"] = quotas
    case["reference"]["scorer_policy_hash"] = contracts.document_hash(POLICY)
    delivered = companies(3)
    checked, record, _, _ = graded(delivered, [breakdown(i, qualified=True) for i in range(3)], case=case)
    assert record["error"] == "grade_quota_exhausted" and record["ledger"]["quota_exhausted"]
    assert _status(checked) is None


def test_runaway_cap_counts_settled_plus_in_flight_reservations():
    ledger = grading.GraderLedger(run_id="run", lease_token_hash="token", budget_microusd=1_000_000,
                                  quotas=CONFIGURATION["scoring_call_quotas"])
    args = dict(run_id="run", lease_token_hash="token", operation_id="openrouter.chat",
                provider="openrouter", funding_source="host", call_doc={})
    assert ledger.reserve_call(**args, call_identity="a", amount_microusd=600_000)["status"] == "reserved"
    assert ledger.reserve_call(**args, call_identity="b", amount_microusd=600_000)["reason"] == "provider_cost_cap"
    assert ledger.budget_exhausted


def test_budget_cap_stops_the_grade_and_leaves_the_job_unverified():
    checked, record, _, _ = graded(companies(), [breakdown(0, qualified=True)], budget=1)
    assert record["error"] == "grade_budget_exhausted"
    assert record["ledger"]["committed_microusd"] == 0 and record["ledger"]["budget_exhausted"]
    assert checked["checks"]["native_coverage"] is False and _status(checked) is None


def test_missing_frozen_quotas_fail_the_grade_closed():
    case = grading_case()
    del case["grading"]["configuration"]["scoring_call_quotas"]
    checked, record, _, _ = graded(companies(), [breakdown(0, qualified=True)], case=case)
    assert record["error"] == "grade_quota_missing" and _status(checked) is None


def test_deepline_response_recovery_settles_once_and_detects_conflicts():
    ledger = grading.GraderLedger(run_id="run", lease_token_hash="token", budget_microusd=10_000_000,
                                  quotas=CONFIGURATION["scoring_call_quotas"])
    args = dict(run_id="run", lease_token_hash="token", call_identity="c")
    ledger.reserve_call(**args, operation_id="deepline.execute", provider="deepline", funding_source="host",
                        amount_microusd=5_000, call_doc={})
    ledger.mark_dispatched(**args)
    recover = dict(args, request_hash="h", execution_key="e", credential_fingerprint="f",
                   request_id="req-1", operation="tool", terminal_response={"status": 200})
    assert ledger.recover_deepline_response(**recover, actual_microusd=None)["status"] == "conflict"
    settled = ledger.recover_deepline_response(**recover, actual_microusd=1_200)
    assert settled["status"] == "settled" and settled["actual_microusd"] == 1_200
    assert ledger.recover_deepline_response(**recover, actual_microusd=1_200)["status"] == "settled"
    assert ledger.recover_deepline_response(**dict(recover, request_id="req-2"), actual_microusd=1_200)[
        "status"] == "conflict"
    assert ledger.document()["settled_microusd"] == 1_200


def test_the_per_grade_transport_is_closed():
    closed = []

    class Transport(bt.FakeTransport):
        def close(self):
            closed.append(True)

    def build(lease, configuration):
        return grading.PlatformGradeBroker(lease, configuration, keys=bt.HOST_KEYS, price_table=bt.price_table(),
                                           transport=Transport([]), budget_microusd=1_000_000)

    grading.run_grade(grading_case(), companies(), scripted_channel({"type": "grade_error", "code": "x"}),
                      job_id="job-1", broker_factory=build)
    assert closed == [True]


@pytest.mark.parametrize("events,code", [
    ([{"type": "grade_error", "code": "judge_timeout"}] * 3, "worker_judge_timeout"),
    ([{"type": "grade_error", "code": "scoring_output_invalid"}], "worker_scoring_output_invalid"),
    ([{"type": "research_result"}], "grade_protocol"),
    ([], "grade_protocol"),  # The worker closed the channel.
])
def test_grade_failure_finishes_the_job_unverified(events, code):
    checked, record = grading.run_grade(
        grading_case(), companies(), scripted_channel(*events), job_id="job-1", broker_factory=fake_broker())
    assert record["error"] == code
    assert checked["checks"]["native_coverage"] is False and _status(checked) is None


def _starts(channel):
    channel[1].seek(0)
    frames = []
    while True:
        line = channel[1].readline()
        if not line:
            return frames
        frame = json.loads(line)
        if frame["type"] == "grade_start":
            frames.append(frame["lease"])


def test_judge_error_is_retried_like_arena_and_then_graded():
    case, delivered = grading_case(), companies()
    lease = grading.build_grade_lease(case, delivered, job_id="job-1")
    channel = scripted_channel(
        {"type": "grade_error", "code": "judge_error"},
        {"type": "grade_provider", "frame": judge_frame(delivered[0], 0)},
        {"type": "grade_error", "code": "judge_timeout"},
        {"type": "grade_provider", "frame": judge_frame(delivered[0], 1)},
        {"type": "grade_result", "document": grade_document(lease, [breakdown(0, qualified=True)])})
    checked, record = grading.run_grade(case, delivered, channel, job_id="job-1",
                                        broker_factory=fake_broker(calls=2))
    assert "error" not in record and _status(checked) == "accepted"
    assert [a["outcome"] for a in record["attempts"]] == ["worker_judge_error", "worker_judge_timeout",
                                                         "grade_result"]
    starts = _starts(channel)
    assert [(s["run_id"], s["attempt"]) for s in starts] == [
        ("research-grade-score:job-1", 1), ("research-grade-score:job-1:2", 2), ("research-grade-score:job-1:3", 3)]
    assert all(s["scored_run_id"] == "research-grade:job-1" for s in starts)
    ledger = record["ledger"]
    assert ledger["attempt_run_ids"] == [s["run_id"] for s in starts]
    # One shared ledger: both attempts' judge calls, each under its own run id.
    assert {e["run_id"] for e in ledger["entries"]} == {"research-grade-score:job-1:2", "research-grade-score:job-1:3"}
    assert ledger["committed_microusd"] == 40


def test_an_earlier_attempts_judge_calls_do_not_back_the_final_attempt():
    # Attempt 1 judges both companies and fails; attempt 2 returns verdicts without any call.
    case, delivered = grading_case(), companies(2)
    lease = grading.build_grade_lease(case, delivered, job_id="job-1")
    channel = scripted_channel(
        {"type": "grade_provider", "frame": judge_frame(delivered[0], 0)},
        {"type": "grade_provider", "frame": judge_frame(delivered[1], 1)},
        {"type": "grade_error", "code": "judge_error"},
        {"type": "grade_result", "document": grade_document(
            lease, [breakdown(0, qualified=True), breakdown(1, qualified=True)])})
    checked, record = grading.run_grade(case, delivered, channel, job_id="job-1",
                                        broker_factory=fake_broker(calls=2))
    assert [a["outcome"] for a in record["attempts"]] == ["worker_judge_error", "grade_result"]
    assert len(record["ledger"]["calls"]) == 2
    assert [(c["covered"], c["judge_calls"]) for c in record["classes"]] == [(False, [])] * 2
    assert _status(checked) is None


def test_three_judge_errors_leave_the_job_unverified():
    channel = scripted_channel(*[{"type": "grade_error", "code": "judge_error"}] * 3)
    checked, record = grading.run_grade(grading_case(), companies(), channel, job_id="job-1",
                                        broker_factory=fake_broker())
    assert record["error"] == "worker_judge_error" and len(record["attempts"]) == 3
    assert len(_starts(channel)) == 3 and _status(checked) is None


def test_a_cap_refusal_is_never_retried():
    delivered = companies()
    channel = scripted_channel(
        {"type": "grade_provider", "frame": judge_frame(delivered[0])},
        {"type": "grade_error", "code": "judge_error"})
    checked, record = grading.run_grade(grading_case(), delivered, channel, job_id="job-1",
                                        broker_factory=fake_broker(budget=1))
    assert record["error"] == "worker_judge_error" and record["ledger"]["budget_exhausted"]
    assert len(record["attempts"]) == 1 and len(_starts(channel)) == 1 and _status(checked) is None


def test_retries_share_the_single_grade_deadline(monkeypatch):
    now = [0.0]

    def clock():
        now[0] += 700.0  # Each read takes a long while.
        return now[0]

    channel = scripted_channel(*[{"type": "grade_error", "code": "judge_timeout"}] * 3)
    checked, record = grading.run_grade(grading_case(), companies(), channel, job_id="job-1",
                                        broker_factory=fake_broker(), clock=clock)
    assert record["error"] == "grade_timeout" and len(record["attempts"]) < 3
    assert _status(checked) is None


def test_a_silent_worker_ends_in_grade_timeout(monkeypatch):
    reader_fd, writer_fd = os.pipe()
    reader = os.fdopen(reader_fd, "rb")
    monkeypatch.setattr(grading, "GRADE_SECONDS", 0.3)
    started = time.monotonic()
    try:
        with pytest.raises(grading.GradeUnavailable, match="grade_timeout"):
            grading.relay_grade(reader, io.BytesIO(), {"run_id": "r"}, None, grading.Transcript(), seconds=0.3)
    finally:
        os.close(writer_fd)
        reader.close()
    assert time.monotonic() - started < 5


def test_unavailable_platform_keys_leave_the_job_unverified():
    def missing(lease, configuration):
        raise grading.GradeUnavailable("platform_keys_unavailable")

    checked, record = grading.run_grade(
        grading_case(), companies(), scripted_channel(), job_id="job-1", broker_factory=missing)
    assert record["error"] == "platform_keys_unavailable" and _status(checked) is None


# -- persistence and export ---------------------------------------------------


def test_persisted_grade_artifacts_round_trip(tmp_path):
    from lab_arena.collection_workflow import read_artifact
    from lab_arena.service import LocalObjectStore

    _, record, _, _ = graded(companies(), [breakdown(0, qualified=True)])
    objects = LocalObjectStore(tmp_path)
    refs = grading.persist_grade(objects, "batch-1", "job-1", record)
    assert set(refs) == {"lease", "output", "classes", "ledger", "transcript", "summary"}
    summary = read_artifact(objects, "batch-1", "job-1", "research-grade-summary", refs["summary"], 1 << 20)
    assert summary["grader"] == grading.GRADER and summary["platform_cost_microusd"] == 20


def test_export_keeps_transcript_hashes_and_drops_evidence_text_after_redaction():
    _, record, _, _ = graded(companies(), [breakdown(0, qualified=True)])
    artifacts = {name: record[name] for name in ("lease", "output", "classes", "ledger", "transcript")}
    artifacts["summary"] = {"grader": grading.GRADER}
    clean = grading.exportable_grade(artifacts)
    assert set(clean["transcript"]) == {"schema", "event_hashes"}
    assert len(clean["transcript"]["event_hashes"]) == len(record["transcript"]["events"])
    assert clean["output"] == record["output"] and clean["summary"]["export_redacted"] is False
    assert clean["classes"][0]["source_evidence"]
    secret = "sk-or-v1-" + "a" * 48
    leaked = deepcopy(artifacts)
    leaked["output"]["breakdowns"][0]["failure_reason"] = "Authorization: Bearer " + secret
    leaked["classes"][0]["source_evidence"][0]["text"] = secret
    redacted = grading.exportable_grade(leaked)
    text = json.dumps(redacted)
    assert secret not in text and "Bearer " + secret not in text
    assert redacted["output"]["redacted"] and "breakdowns" not in redacted["output"]
    assert redacted["classes"][0]["source_evidence"] == [] and redacted["classes"][0]["redacted"]
    assert redacted["summary"]["export_redacted"] is True


# -- platform keys ------------------------------------------------------------


class Secrets:
    def __init__(self, value):
        self.value, self.calls = value, []

    def get_secret_value(self, SecretId):
        self.calls.append(SecretId)
        return {"SecretString": self.value}


KEYS = {"LAB_ARENA_OPENROUTER_API_KEY": "sk-or-v1-secret", "LAB_ARENA_DEEPLINE_API_KEY": "dl-secret",
        "LAB_ARENA_SCRAPINGDOG_API_KEY": "dog-secret"}


def test_platform_keys_prefer_environment_then_secret(capsys):
    client = Secrets("{}")
    assert grading.platform_keys(dict(KEYS), client) == {
        "openrouter": "sk-or-v1-secret", "deepline": "dl-secret", "scrapingdog": "dog-secret"}
    assert client.calls == []
    as_json = Secrets(json.dumps(dict(KEYS, OTHER_SECRET="ignored")))
    keys = grading.platform_keys({"LEADPOET_GATEWAY_ENV_SECRET_ID": "custom/id"}, as_json)
    assert as_json.calls == ["custom/id"] and set(keys) == {"openrouter", "deepline", "scrapingdog"}
    as_text = Secrets("\n".join(f"export {k}='{v}'" for k, v in KEYS.items()))
    assert grading.platform_keys({}, as_text)["deepline"] == "dl-secret"
    assert as_text.calls == [grading.DEFAULT_SECRET_ID]
    with pytest.raises(grading.GradeUnavailable, match="platform_keys_unavailable") as info:
        grading.platform_keys({}, Secrets(json.dumps({"LAB_ARENA_OPENROUTER_API_KEY": "sk-or-v1-secret"})))
    assert "secret" not in str(info.value.args)
    captured = capsys.readouterr()
    assert "secret" not in captured.out + captured.err


def test_grade_budget_is_configurable():
    assert grading.grade_budget({}) == grading.DEFAULT_BUDGET_MICROUSD == 10_000_000
    assert grading.grade_budget({grading.BUDGET_ENV: "250000"}) == 250000


# -- Primary worker protocol --------------------------------------------------


def _worker_config(root):
    rootfs = root / "img" / "rootfs"
    rootfs.mkdir(parents=True)
    (rootfs.parent / ".exported").write_text(DIGEST)
    return SimpleNamespace(rootfs=rootfs, image_digest=DIGEST, work_dir=root)


def _sandbox_result(document):
    return runtime.SandboxResult(
        exit_code=0, timed_out=False, stdout=b"", stderr=b"", stdout_truncated=False,
        stderr_truncated=False, wall_seconds=1.0, cpu_seconds=1.0, max_rss_bytes=0,
        output_bytes=json.dumps(document).encode() if document is not None else None, output_path="")


def test_worker_grade_round_trip_with_fake_scorer_sandbox(monkeypatch):
    from scripts import collection_research_worker as worker

    case, delivered = grading_case(), companies()
    with tempfile.TemporaryDirectory(prefix="g", dir="/tmp") as short:
        config = _worker_config(Path(short))
        seen = {}

        class Sandbox:
            def run_icp(self, spec, **kwargs):
                document = json.loads((spec.input_dir / runtime.INPUT_FILE_NAME).read_bytes())
                seen.update(entry=spec.entry_command, wall=spec.wall_clock_seconds,
                            trusted=spec.extra_environment.get(shim.TRUSTED_SCORER_ENV),
                            companies=document["companies"], clock=kwargs.get("clock"))
                monkeypatch.setenv(shim.WORKER_SOCKET_ENV, str(spec.socket_path))
                status, _, body = shim.dispatch("openrouter.chat", judge_frame(delivered[0])["parameters"], 60000)
                seen["judge"] = (status, json.loads(body)["choices"][0]["message"]["content"])
                return _sandbox_result(grade_document(lease, [breakdown(0, qualified=True)]))

        to_worker_r, to_worker_w = os.pipe()
        to_gateway_r, to_gateway_w = os.pipe()
        gateway_reader, gateway_writer = os.fdopen(to_gateway_r, "rb"), os.fdopen(to_worker_w, "wb")
        worker_reader, worker_writer = os.fdopen(to_worker_r, "rb"), os.fdopen(to_gateway_w, "wb")
        lease = grading.build_grade_lease(case, delivered, job_id="job-1")

        def primary():
            start = receive(worker_reader)
            send(worker_writer, worker._grade(config, start, worker_reader, worker_writer, Sandbox()))

        thread = threading.Thread(target=primary, daemon=True)
        thread.start()
        checked, record = grading.run_grade(
            case, delivered, (gateway_reader, gateway_writer), job_id="job-1", broker_factory=fake_broker())
        thread.join(30)
        for stream in (gateway_reader, gateway_writer, worker_reader, worker_writer):
            stream.close()
    assert "error" not in record, record.get("error")
    assert seen["entry"] == runtime.SCORER_ENTRY_COMMAND and seen["trusted"] == "1"
    assert seen["wall"] == 900 and seen["companies"] == delivered and callable(seen["clock"])
    assert seen["judge"] == (200, "match")
    assert record["classes"][0]["class"] == "qualified" and _status(checked) == "accepted"
    assert record["ledger"]["committed_microusd"] == 20


def test_worker_stops_the_sandbox_promptly_when_the_relay_closes(monkeypatch):
    from scripts import collection_research_worker as worker

    lease = grading.build_grade_lease(grading_case(), companies(), job_id="job-1")
    with tempfile.TemporaryDirectory(prefix="g", dir="/tmp") as short:
        config = _worker_config(Path(short))
        seen = {}

        class Sandbox:
            def run_icp(self, spec, *, clock):
                monkeypatch.setenv(shim.WORKER_SOCKET_ENV, str(spec.socket_path))
                with pytest.raises(shim.ShimError):
                    shim.dispatch("openrouter.chat", judge_frame(companies()[0])["parameters"], 60000)
                # The sandbox's deadline loop sees its clock pass the wall clock.
                seen["past_deadline"] = clock() > time.monotonic() + spec.wall_clock_seconds
                return _sandbox_result(None)

        closed = io.BytesIO()  # EOF: the gateway is gone.
        reply = worker._grade(config, {"type": "grade_start", "lease": lease}, closed, io.BytesIO(), Sandbox())
    assert reply == {"type": "grade_error", "code": "relay_closed"}
    assert seen["past_deadline"]


def test_worker_refuses_a_grade_lease_that_is_not_research_scoped(tmp_path):
    from scripts import collection_research_worker as worker

    lease = grading.build_grade_lease(grading_case(), companies(), job_id="job-1")
    for bad in ({"type": "grade_start"}, {"type": "grade_start", "lease": dict(lease, kind="execute")},
                {"type": "grade_start", "lease": dict(lease, scored_run_id="arena-run")}):
        reply = worker._grade(SimpleNamespace(), bad, None, None, None)
        assert reply == {"type": "grade_error", "code": "ValueError"}


def test_worker_signal_judgments_are_local_misses():
    from scripts import collection_research_worker as worker

    api = worker.GradeAPI(None, None, "research-grade-score:job-1")
    claim = api.signal_judgment("r", "t", {"operation": "claim", "company_index": 0, "signal_index": 0})
    assert claim["status"] == "miss"
    assert api.signal_judgment("r", "t", {"operation": "candidates"}) == {"candidates": []}
    done = api.signal_judgment("r", "t", {"operation": "complete", "reference": claim["reference"], "judgment": {}})
    assert done == {"status": "stored", "reference": claim["reference"]}


@pytest.mark.parametrize("first", ["grade_start", "research_start"])
def test_worker_answers_every_grade_attempt_until_the_gateway_closes(tmp_path, monkeypatch, first):
    from contextlib import contextmanager
    from scripts import collection_research_worker as worker

    rootfs = tmp_path / "images" / "digest" / "rootfs"
    rootfs.mkdir(parents=True)
    incoming = [{"type": "grade_start", "lease": {"attempt": 1}}, {"type": "grade_start", "lease": {"attempt": 2}}]
    if first == "research_start":
        incoming.insert(0, {"type": "research_start"})
    sent = []
    replies = iter([{"type": "grade_error", "code": "judge_error"}, {"type": "grade_result", "document": {}}])
    monkeypatch.setattr(worker, "receive", lambda stream, allow_eof=False: incoming.pop(0) if incoming else None)
    monkeypatch.setattr(worker, "send", lambda wire, value: sent.append(value["type"]))
    monkeypatch.setattr(worker.runtime, "RunscRuntime", lambda config: None)
    monkeypatch.setattr(worker, "workspace_cache_lock", lambda *a, **kw: contextmanager(lambda: (yield))())
    monkeypatch.setattr(worker, "run_assignment", lambda *a: {"type": "research_result"})
    monkeypatch.setattr(worker, "_grade", lambda args, start, *rest: next(replies))
    monkeypatch.setattr(worker.sys, "stdout", io.TextIOWrapper(io.BytesIO()))
    monkeypatch.setattr(worker.sys, "stdin", io.TextIOWrapper(io.BytesIO()))
    base = ["--champion-checkout", str(tmp_path), "--rootfs", str(rootfs), "--image-digest", "sha256:" + "0" * 64,
            "--dependencies", str(tmp_path), "--work-dir", str(tmp_path)]
    assert worker.main(base) == 0
    expected = ["grade_error", "grade_result"]
    assert sent == (["research_result"] + expected if first == "research_start" else expected)


def live_scorer_judge_error(lease):
    """The live terminal: the scorer exhausted its own judge attempts and kept partial judgments."""
    from tests.lab_arena.company_judgments_test import _raw

    partial = [{"company_index": i, "cache_key": "sha256:%064x" % (i + 1), "company_input_hash": "sha256:%064x" % (i + 9),
                "authority_slot": 0, "raw_judgment": _raw()} for i in range(4)]
    return {"schema_version": scoring.SCORING_OUTPUT_SCHEMA_VERSION, "scored_run_id": lease["scored_run_id"],
            "failure": "judge_error", "reason": "provider_error",
            "detail": "judge_exhausted attempts=3 company_fit_reverification", "company_judgments": partial}


def test_a_scorer_judge_error_document_is_retried_and_then_graded():
    case, delivered = grading_case(), companies()
    lease = grading.build_grade_lease(case, delivered, job_id="job-1")
    failure = live_scorer_judge_error(lease)
    assert scoring.validate_scoring_output_document(failure)["failure"] == "judge_error"
    channel = scripted_channel(
        {"type": "grade_provider", "frame": judge_frame(delivered[0], 0)},
        {"type": "grade_result", "document": failure},
        {"type": "grade_provider", "frame": judge_frame(delivered[0], 1)},
        {"type": "grade_result", "document": grade_document(lease, [breakdown(0, qualified=True)])})
    checked, record = grading.run_grade(case, delivered, channel, job_id="job-1",
                                        broker_factory=fake_broker(calls=2))
    assert "error" not in record and _status(checked) == "accepted"
    assert [a["outcome"] for a in record["attempts"]] == ["scorer_judge_error", "grade_result"]
    assert [s["attempt"] for s in _starts(channel)] == [1, 2]


def test_three_scorer_judge_errors_leave_the_job_unverified():
    case, delivered = grading_case(), companies()
    lease = grading.build_grade_lease(case, delivered, job_id="job-1")
    channel = scripted_channel(*[{"type": "grade_result", "document": live_scorer_judge_error(lease)}] * 3)
    checked, record = grading.run_grade(case, delivered, channel, job_id="job-1", broker_factory=fake_broker())
    assert record["error"] == "grade_judge_error"
    assert [a["outcome"] for a in record["attempts"]] == ["scorer_judge_error"] * 3
    assert len(_starts(channel)) == 3 and _status(checked) is None


def test_an_invalid_scorer_failure_document_is_not_retried():
    case, delivered = grading_case(), companies()
    lease = grading.build_grade_lease(case, delivered, job_id="job-1")
    failure = {"schema_version": scoring.SCORING_OUTPUT_SCHEMA_VERSION, "scored_run_id": lease["scored_run_id"],
               "failure": "scorer_error"}
    channel = scripted_channel({"type": "grade_result", "document": failure})
    checked, record = grading.run_grade(case, delivered, channel, job_id="job-1", broker_factory=fake_broker())
    assert record["error"] == "grade_output_invalid" and len(_starts(channel)) == 1 and _status(checked) is None
