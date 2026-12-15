"""Company-qualification records: labels, leakage, dedup, splits and manifest."""

from __future__ import annotations

import copy
import hashlib
import json
import stat

import pytest

from lab_arena import training_dataset as dataset
from scripts import prepare_arena_training_dataset as cli

ADAPTER = "qualification_integrity_v2"
ICP = {"icp_id": "icp_20261017_001", "prompt": "B2B software companies hiring sales leaders.",
       "industry": "Software", "employee_count": ["51-200"], "country": "United States",
       "intent_signals": ["Hiring a VP of Sales"], "verified_example_company": "generator-secret.com"}
VERIFIED = [{"matched_icp_signal": 0, "after_decay": 40.0, "judge_verdict": {"decision": "verified"},
             "date_verdict": "in_window", "evidence_urls": ["https://acme-robotics.com/careers"]}]
VERIFIED[0]["judge_verdict"]["verification_trace"] = {
    "verified_source_context": [{"url": "https://acme-robotics.com/careers",
                                 "text": "Acme Robotics is hiring a VP of Sales.",
                                 "source_publication_date": "2026-10-10"}]}


def claim(name="Acme Robotics", domain="acme-robotics.com", slug="acme-robotics"):
    return {"company_name": name, "company_website": "https://" + domain,
            "company_linkedin": "https://www.linkedin.com/company/" + slug,
            "industry": "Software", "employee_count": "51-200",
            "intent_signals": [{"matched_icp_signal": 0, "description": "Hiring a VP of Sales",
                                "date": "2026-10-10", "url": "https://" + domain + "/careers"}]}


def fit(decision="match", **extra):
    return {"gate": "company_fit", "decision": decision, **extra}


def cited_fit_quote(dimension="industry", quote=None):
    quote = quote or ("Acme Robotics is headquartered in California, United States."
                      if dimension == "geography" else
                      "Acme Robotics provides B2B software for robotics teams.")
    return {dimension: {"web_evidence": {
        "url": "https://acme-robotics.com/about",
        "quote": quote}}}


QUALIFIED_FIT_EVIDENCE = {
    "identity": {"web_identity_receipt": {
        "decision": "match", "evidence_source": "company_web_reverification",
        "observed_name": "Acme Robotics", "observed_domain": "acme-robotics.com",
        "observed_linkedin_slug": "acme-robotics"}},
    **cited_fit_quote(),
    **cited_fit_quote("geography"),
    "employee_size": {"web_evidence": {
        "employee_count": "51-200", "provider": "harvestapi_get_company",
        "source_field": "employeeCountRange",
        "url": "https://www.linkedin.com/company/acme-robotics",
        "website": "https://acme-robotics.com"}},
}


JUDGMENTS = {
    "qualified": {"company_qualified": True, "final_score": 80, "failure_reason": None,
                  "verifier_gate_receipts": [fit(company_fit_dimensions={
                      "identity": "match", "employee_size": "match", "industry": "match",
                      "geography": "match"},
                      dimension_evidence=QUALIFIED_FIT_EVIDENCE)],
                  "intent_signals_detail": VERIFIED},
    "wrong_fit": {"company_qualified": False, "final_score": 0, "failure_reason": "Company fit failed: industry",
                  "verifier_gate_receipts": [fit("mismatch", company_fit_dimensions={
                      "industry": "mismatch", "geography": "match"}, required_attribute_decision="mismatch",
                      dimension_evidence={**cited_fit_quote(
                          quote="Acme Robotics sells industrial robots, not software."), "required_attribute": {
                          "web_evidence": {"url": "https://acme-robotics.com/products",
                                           "quote": "Acme Robotics sells industrial robots."}}})],
                  "intent_signals_detail": None},
    "fit_unproven": {"company_qualified": False, "final_score": 0,
                     "failure_reason": "Company fit unavailable: unproven dimensions industry",
                     "verifier_gate_receipts": [fit("unavailable", failure_class="insufficient_fit_evidence",
                                                    company_fit_dimensions={"industry": "unavailable"},
                                                    dimension_evidence=cited_fit_quote())],
                     "intent_signals_detail": None},
    "intent_unverified": {"company_qualified": False, "final_score": 0,
                          "failure_reason": "Primary intent evidence unverified: no dated source",
                          "verifier_gate_receipts": [fit(company_fit_dimensions={
                              "identity": "match", "employee_size": "match", "industry": "match",
                              "geography": "match"}, dimension_evidence=QUALIFIED_FIT_EVIDENCE)],
                          "intent_signals_detail": [{"matched_icp_signal": 0, "after_decay": 0.0,
                                                     "judge_verdict": {"decision": "rejected_three_stage"}}]},
    "duplicate": {"company_qualified": False, "duplicate_company": True, "final_score": 0,
                  "failure_reason": "Duplicate company identity", "verifier_gate_receipts": []},
    "exhausted": {"company_qualified": False, "final_score": 0, "failure_reason": "Company verification exhausted",
                  "verifier_gate_receipts": [fit("unavailable", failure_class="company_verification_exhausted")]},
    "contract": {"company_qualified": False, "final_score": 0, "failure_reason": "company model contract incompatible",
                 "verifier_gate_receipts": [fit("unavailable", failure_class="model_contract_incompatible")]},
}


def row(index, company, kind=None, status="scored"):
    judgment = copy.deepcopy(JUDGMENTS[kind]) if kind else None
    if kind in {"wrong_fit", "fit_unproven"}:
        judgment["intent_signals_detail"] = copy.deepcopy(VERIFIED)
    if kind == "intent_unverified":
        judgment["intent_signals_detail"][0]["judge_verdict"]["verification_trace"] = copy.deepcopy(
            VERIFIED[0]["judge_verdict"]["verification_trace"])
    return {"company_index": index, "company": company, "label_status": status,
            "judgment": judgment}


def seal(document):
    """Hash an example the way the exporter does, after a test edits it."""
    document["example_hash"] = dataset._hash({key: value for key, value in document.items() if key != "example_hash"})
    return document


def example(run="arena-2026-10-18:sub-1:1:0:1", rows=(), *, round_id="arena-2026-10-18", **changes):
    document = {
        "schema_version": dataset.EXAMPLE_SCHEMA_VERSION,
        "example_id": "sha256:" + hashlib.sha256(run.encode()).hexdigest(),
        "run_id": run, "score_run_id": run + ":score:1", "round_id": round_id, "round_status": "published",
        "submission_id": "sub-1", "role": "miner", "stage": 1, "icp_position": 0,
        "evaluation_date": "2026-10-18",
        "configuration": {"scorer_policy": {"scoring_adapter_version": ADAPTER},
                          "scorer_image_digest": "sha256:" + "a" * 64, "integrity_policy": "arena_integrity_v1"},
        "icp": copy.deepcopy(ICP), "input_snapshots": {},
        "output": {"companies": [item["company"] for item in rows]}, "companies": list(rows),
        "judgment": {}, "source": {"normalized_sha256": "sha256:" + "b" * 64},
        "privacy": {"context_redactions": []},
        "completeness": {"complete": False, "incomplete_reasons": ["direct_web_content_not_captured"],
                         "dimensions": {"context": True, "input_output_label": True, "exact_inputs": True}},
    }
    document.update(changes)
    return seal(document)


def test_unreviewed_binary_audit_bytes_do_not_enter_company_dataset():
    marker = "UNREVIEWED_BINARY_PAYLOAD"
    row = {"company_index": 0, "company": claim(), "label_status": "scored",
           "judgment": copy.deepcopy(JUDGMENTS["qualified"])}
    source = example(rows=[row], worker_observation_artifacts={
        "execute:1": {"payload": {"agent_observations": [{"kind": "web_fetch_binary",
            "data": {"body_b64": marker, "privacy_review": "unreviewed_binary"}}]}}})
    records = dataset.records_from_example(source)
    assert len(records) == 1
    assert marker not in json.dumps(records)
    assert "body_b64" not in json.dumps(records)


@pytest.mark.parametrize("kind,label,sub_reason", [
    ("qualified", "qualified", None),
    ("wrong_fit", "wrong_fit", "industry,required_attribute"),
    ("fit_unproven", "insufficient_evidence", "fit_insufficient_fit_evidence"),
    ("intent_unverified", "insufficient_evidence", "primary_intent_unverified"),
    ("duplicate", "duplicate", None),
    ("exhausted", "provider_error", "company_verification_exhausted"),
    ("contract", "invalid_submission", "model_contract_incompatible"),
])
def test_labels_come_from_the_stored_verdict(kind, label, sub_reason):
    assert dataset.classify(row(0, claim(), kind)) == (label, sub_reason)


def test_non_verdict_rows_are_never_negatives():
    assert dataset.classify(row(3, claim(), status="outside_evaluated_slice")) == ("outside_scored_slice", None)
    assert dataset.classify(row(0, claim(), status="skipped")) == ("bucket_skipped", "submitted_employee_bucket")
    assert dataset.classify(row(0, claim())) == ("unjudged", "scored")


def test_checked_investigation_inputs_do_not_replace_missing_criterion_proof():
    company = row(0, claim(), "fit_unproven")
    receipt = company["judgment"]["verifier_gate_receipts"][0]
    receipt.pop("dimension_evidence")
    receipt["supporting_receipts"] = [{
        "gate": "company_evidence_investigation",
        "checked_source_provenance": {
            "schema": "checked_investigation_sources_v1",
            "scope": "investigation_request_only_not_criterion_proof",
            "unproven_claims": {"industry": {"status": "UNPROVEN"}},
            "sources": [{"kind": "loaded_page_excerpt", "url": "https://acme-robotics.com/about",
                         "shown_content_sha256": "sha256:" + "a" * 64}]}}]
    splits, manifest = dataset.build([example(rows=[company])])
    assert not splits["train"] and not splits["eval"]
    assert len(splits["analysis"]) == 1
    assert manifest["counts"]["trainable_records_by_evidence_exclusion"] == {
        "missing_fit_gap_source_evidence": 1}


def test_input_keeps_retained_source_text_without_label_leakage():
    records = dataset.records_from_example(example(rows=[row(0, claim(), "qualified")]))
    record = records[0]
    assert set(record["input"]) == {"icp", "icp_source", "evaluation_date", "company", "source_evidence"}
    assert record["input"]["icp_source"] == "agent_visible_projection"
    rendered = json.dumps(record["input"])
    for leaked in ("generator-secret", "company_qualified", "verifier_gate_receipts", "judge_verdict", "label_status"):
        assert leaked not in rendered
    assert record["label"]["class"] == "qualified" and record["label"]["primary_intent_verified"] is True
    by_kind = {item["content_kind"]: item for item in record["input"]["source_evidence"]
               if item["content_kind"] != "verifier_source_quote"}
    quoted = {item["dimension"]: item["text"] for item in record["input"]["source_evidence"]
              if item["content_kind"] == "verifier_source_quote"}
    assert quoted["industry"] == "Acme Robotics provides B2B software for robotics teams."
    assert quoted["geography"] == "Acme Robotics is headquartered in California, United States."
    assert by_kind["company_identity_observation"]["observed_domain"] == "acme-robotics.com"
    assert by_kind["structured_provider_fact"]["employee_count"] == "51-200"
    assert by_kind["retained_page_excerpt"] == {
        "content_kind": "retained_page_excerpt", "matched_icp_signal": 0,
        "url": "https://acme-robotics.com/careers", "text": "Acme Robotics is hiring a VP of Sales.",
        "source_publication_date": "2026-10-10", "retrieved_at": None,
        "provenance": "verified_source_context"}
    snapshot = {"input": {"icp": {"industry": "Software", "output_schema_version": "v6"}}, "privacy": {"redacted": False}}
    with_snapshot = example(rows=[row(0, claim(), "qualified")])
    with_snapshot["input_snapshots"] = {with_snapshot["run_id"]: snapshot}
    exact = dataset.records_from_example(with_snapshot)[0]["input"]
    assert exact["icp"] == snapshot["input"]["icp"] and exact["icp_source"] == "input_snapshot"


def test_unjudged_execution_keeps_its_companies_for_analysis_only():
    document = example(rows=[row(0, claim(), "qualified")])
    document["companies"] = []
    splits, manifest = dataset.build([seal(document)])
    assert [record["label"]["class"] for record in splits["analysis"]] == ["unjudged"]
    assert splits["train"] == splits["eval"] == []


@pytest.mark.parametrize("changes,reason", [
    ({"schema_version": "other"}, "example_schema_unsupported"),
    ({"round_id": "arena-2026-10-18-probe"}, "not_a_published_production_round"),
    ({"round_status": "stage1_scoring"}, "not_a_published_production_round"),
    ({"configuration": {"scorer_policy": {"scoring_adapter_version": "qualification_style_v1"}}},
     "scorer_adapter_without_company_labels"),
    ({"completeness": {"dimensions": {"context": True, "input_output_label": False}, "incomplete_reasons": []}},
     "label_unverified"),
    ({"completeness": {"dimensions": {"context": True, "input_output_label": True},
                       "incomplete_reasons": ["scorer_image_identity_missing"]}}, "label_authority_unverified"),
    ({"completeness": {"dimensions": {"context": True, "input_output_label": True},
                       "incomplete_reasons": ["runtime_input_context_mismatch"]}}, "input_conflict"),
])
def test_unusable_examples_are_excluded_and_counted(changes, reason):
    document = example(rows=[row(0, claim(), "qualified")], **changes)
    assert dataset.example_exclusion(document, dataset.Rules()) == reason
    splits, manifest = dataset.build([document])
    assert not any(splits.values())
    assert manifest["counts"]["examples_excluded"] == {reason: 1}
    cohort = dataset.Rules(scorer_image_digest="sha256:" + "c" * 64)
    assert dataset.example_exclusion(example(rows=[row(0, claim(), "qualified")]), cohort) == "outside_scorer_cohort"


def test_redaction_drops_only_records_whose_own_input_carries_it():
    # A credential redaction elsewhere in a run does not exclude a clean row.
    # A redaction in the selected page excerpt does exclude that row.
    in_url = claim("Beta Labs", "beta-labs.com", "beta-labs")
    in_url["intent_signals"][0]["url"] = "https://beta-labs.com/careers?token=%5BREDACTED%5D"
    in_text = claim("Gamma Inc", "gamma.com", "gamma")
    in_text["company_name"] = "Gamma [REDACTED]"
    document = example(rows=[row(0, claim(), "qualified"), row(1, in_url, "wrong_fit"),
                             row(2, in_text, "wrong_fit")],
                       privacy={"context_redactions": ["credential"]})
    assert dataset.example_exclusion(document, dataset.Rules()) is None
    splits, manifest = dataset.build([document])
    kept = [record["input"]["company"]["company_name"] for name in ("train", "eval") for record in splits[name]]
    assert kept == ["Acme Robotics"]
    assert manifest["counts"]["examples_used"] == 1 and manifest["counts"]["records_privacy_filtered"] == 2
    in_icp = example("run-icp", [row(0, claim("Delta", "delta.com", "delta"), "qualified")],
                     icp={**ICP, "prompt": "Companies hiring [REDACTED] leaders."})
    splits, manifest = dataset.build([in_icp])
    assert not any(splits.values()) and manifest["counts"]["records_privacy_filtered"] == 1
    in_source = example("run-source", [row(0, claim(), "qualified")])
    in_source["companies"][0]["judgment"]["intent_signals_detail"][0]["judge_verdict"]["verification_trace"][
        "verified_source_context"][0]["text"] = "Acme [REDACTED]"
    splits, manifest = dataset.build([seal(in_source)])
    assert not any(splits.values()) and manifest["counts"]["records_privacy_filtered"] == 1


def test_build_verifies_each_export_once_before_grouping_and_label_selection(monkeypatch):
    valid = example(rows=[row(0, claim(), "qualified")])
    edited = copy.deepcopy(valid)
    edited["submission_id"] = "edited"
    excluded = example("other", rows=[row(0, claim(), "qualified")], submission_id="other")
    excluded["completeness"]["dimensions"]["input_output_label"] = False
    seal(excluded)
    sources = [valid, edited, excluded]
    expected = dataset.build(sources, split_sources=sources)
    hashed = []
    original = dataset._hash

    def measure(value):
        if isinstance(value, dict) and value.get("schema_version") == dataset.EXAMPLE_SCHEMA_VERSION:
            hashed.append(value["submission_id"])
        return original(value)

    monkeypatch.setattr(dataset, "_hash", measure)
    splits, manifest = dataset.build(iter(sources))
    assert hashed == ["sub-1", "edited", "other"]
    assert (splits, manifest) == expected
    assert manifest["split_source_hashes"] == sorted([valid["example_hash"], excluded["example_hash"]])
    assert manifest["counts"]["examples_excluded"] == {"example_hash_mismatch": 1, "label_unverified": 1}


def test_source_and_records_share_company_keys_only_within_one_export(monkeypatch):
    first = row(0, claim("First", "first.com", "first"), "qualified")
    second = row(1, claim("Second", "second.com", "second"), "qualified")
    first["judgment"]["company_identity_alias_keys"] = ["alias:verified"]
    second["judgment"]["company_identity_key"] = "verified:second"
    unjudged = example("b", output={"companies": [claim()]})
    documents = [example("a", [first, second]), unjudged]
    expected = dataset.build(documents, split_sources=documents)
    original = dataset.company_keys
    seen = []

    def track(company):
        seen.append(company["company_name"])
        return original(company)

    monkeypatch.setattr(dataset, "company_keys", track)
    assert dataset.build(iter(documents)) == expected
    assert seen == ["First", "Second", "Acme Robotics"]


def test_an_edited_example_no_longer_matches_its_hash():
    document = example(rows=[row(0, claim(), "wrong_fit")])
    document["companies"][0]["judgment"] = copy.deepcopy(JUDGMENTS["qualified"])
    assert dataset.example_exclusion(document, dataset.Rules()) == "example_hash_mismatch"
    splits, manifest = dataset.build([document])
    assert not any(splits.values())
    assert manifest["counts"]["examples_excluded"] == {"example_hash_mismatch": 1}
    assert dataset.example_exclusion(seal(document), dataset.Rules()) is None


def test_policy_digest_is_shared_only_within_one_nonempty_export(monkeypatch):
    export = example(rows=[row(0, claim(), "qualified"), row(1, claim(), "duplicate")])
    policy = export["configuration"]["scorer_policy"]
    hash_value = dataset._hash
    seen = []

    def track(value):
        digest = hash_value(value)
        if value is policy:
            seen.append(digest)
        return digest

    monkeypatch.setattr(dataset, "_hash", track)
    for revision in (1, 2):
        policy["revision"] = revision
        records = dataset.records_from_example(seal(export))
        assert [r["meta"]["scorer_policy_hash"] for r in records] == [hash_value(policy)] * 2
    assert dataset.records_from_example(example(configuration={"scorer_policy": policy})) == []
    assert len(seen) == 2 and seen[0] != seen[1]


def test_equal_record_ids_still_break_ties_with_the_full_hash():
    first, second = (row(0, claim(), "qualified") for _ in range(2))
    second["judgment"]["failure_reason"] = "other"
    export = example(rows=[first, second])
    records = dataset.records_from_example(export)
    splits, _ = dataset.build([export])
    kept, = splits["train"] + splits["eval"]
    for record in records:
        record["group_keys"]["claim_key"] = kept["group_keys"]["claim_key"]
    expected = min(records, key=dataset._hash)
    assert kept["label"] == expected["label"]


def test_unique_claims_hash_the_final_records_once(monkeypatch):
    _check_final_hashes(monkeypatch, ["run-a"])


def test_distinct_ids_hash_only_the_final_record(monkeypatch):
    _check_final_hashes(monkeypatch, ["run-a", "run-b"])


def _check_final_hashes(monkeypatch, runs):
    exports = [example(run, [row(0, claim(), "qualified")]) for run in runs]
    original = copy.deepcopy(exports)
    winner = min(dataset.records_from_example(doc)[0]["record_id"] for doc in exports)
    record_hashes = []
    hash_value = dataset._hash

    def track(value):
        digest = hash_value(value)
        if isinstance(value, dict) and "record_id" in value and "group_keys" in value:
            record_hashes.append(digest)
        return digest

    monkeypatch.setattr(dataset, "_hash", track)
    splits, manifest = dataset.build(exports)
    split = "train" if splits["train"] else "eval"
    record, = splits[split]
    assert record_hashes == manifest["record_hashes"][split] == [hash_value(record)]
    assert record["record_id"] == winner
    assert exports == original


def test_repeated_claims_count_once_and_conflicting_verdicts_are_left_out():
    same = [example("run-a", [row(0, claim(), "qualified")]), example("run-b", [row(0, claim(), "qualified")])]
    splits, manifest = dataset.build(same)
    assert sum(len(items) for items in splits.values()) == 1
    assert manifest["counts"]["duplicate_records_merged"] == 1
    conflict = [example("run-a", [row(0, claim(), "qualified")]), example("run-b", [row(0, claim(), "wrong_fit")])]
    splits, manifest = dataset.build(conflict)
    assert not any(splits.values()) and manifest["counts"]["conflicting_label_groups_excluded"] == 1
    # Falling outside the scored slice is not a verdict and does not conflict.
    mixed = [example("run-a", [row(0, claim(), "qualified")]),
             example("run-b", [row(0, claim(), status="outside_evaluated_slice")])]
    splits, _ = dataset.build(mixed)
    assert len(splits["train"] + splits["eval"]) == 1 and len(splits["analysis"]) == 1


def test_the_same_claim_on_another_date_is_a_separate_input():
    # Intent recency depends on the date, so a later verdict is not a conflict.
    dated = [example("run-a", [row(0, claim(), "qualified")]),
             example("run-b", [row(0, claim(), "intent_unverified")], round_id="arena-2026-10-19",
                     evaluation_date="2026-10-19")]
    splits, manifest = dataset.build(dated)
    labels = sorted(record["label"]["class"] for name in ("train", "eval") for record in splits[name])
    assert labels == ["insufficient_evidence", "qualified"]
    assert manifest["counts"]["conflicting_label_groups_excluded"] == 0
    assert manifest["counts"]["duplicate_records_merged"] == 0
    # Both dates describe one company, so they still share a split.
    assert len({record["group_keys"]["company_cluster"] for name in ("train", "eval") for record in splits[name]}) == 1


def test_missing_retained_page_text_keeps_label_in_analysis():
    document = example(rows=[row(0, claim(), "qualified")])
    document["companies"][0]["judgment"]["intent_signals_detail"][0]["judge_verdict"].pop("verification_trace")
    splits, manifest = dataset.build([seal(document)])
    assert not splits["train"] and not splits["eval"]
    assert splits["analysis"][0]["label"]["class"] == "qualified"
    assert splits["analysis"][0]["selection_exclusion"] == "missing_primary_signal_source_evidence"
    assert manifest["counts"]["trainable_records_by_evidence_exclusion"] == {
        "missing_primary_signal_source_evidence": 1}


def test_large_retained_page_is_not_silently_clipped():
    document = example(rows=[row(0, claim(), "qualified")])
    source = document["companies"][0]["judgment"]["intent_signals_detail"][0]["judge_verdict"][
        "verification_trace"]["verified_source_context"][0]
    source["text"] = "A" * (dataset._MAX_SOURCE_BYTES + 1) + " decisive ending"
    record = dataset.records_from_example(seal(document))[0]
    assert record["input"]["source_evidence"] == []
    assert record["source_evidence_error"] == "retained_source_evidence_overflow"
    splits, manifest = dataset.build([document])
    assert not splits["train"] and not splits["eval"]
    assert splits["analysis"][0]["selection_exclusion"] == "retained_source_evidence_overflow"
    assert manifest["counts"]["trainable_records_by_evidence_exclusion"] == {
        "retained_source_evidence_overflow": 1}


def test_wrong_fit_requires_quotes_for_each_mismatched_dimension():
    document = example(rows=[row(0, claim(), "wrong_fit")])
    record = dataset.records_from_example(document)[0]
    quoted = {item["dimension"] for item in record["input"]["source_evidence"]
              if item["content_kind"] == "verifier_source_quote"}
    assert quoted == {"industry", "required_attribute"}
    document["companies"][0]["judgment"]["verifier_gate_receipts"][0]["dimension_evidence"].pop(
        "required_attribute")
    splits, _ = dataset.build([seal(document)])
    assert not splits["train"] and not splits["eval"]
    assert splits["analysis"][0]["selection_exclusion"] == "missing_wrong_fit_source_evidence"


def test_verified_identity_aliases_keep_distinct_submitted_claims_together():
    first = example("run-one", [row(0, claim("One", "one.example", "one"), "qualified")])
    second = example("run-two", [row(0, claim("Two", "two.example", "two"), "qualified")])
    for document in (first, second):
        document["companies"][0]["judgment"]["company_identity_alias_keys"] = ["verified:shared.example"]
        seal(document)
    splits, _ = dataset.build([first, second], dataset.Rules(eval_percent=50))
    records = splits["train"] + splits["eval"]
    assert len(records) == 2
    assert len({record["group_keys"]["company_cluster"] for record in records}) == 1
    assert not (splits["train"] and splits["eval"])


def test_same_example_id_with_two_valid_export_hashes_is_order_independent():
    first = example(rows=[row(0, claim(), "qualified")])
    second = copy.deepcopy(first)
    second["companies"][0]["judgment"]["failure_reason"] = "same result with revised metadata"
    seal(second)
    assert first["example_id"] == second["example_id"] and first["example_hash"] != second["example_hash"]
    assert dataset.build([first, second]) == dataset.build([second, first])


def test_duplicate_prefers_complete_source_evidence():
    complete = example("run-complete", [row(0, claim(), "qualified")])
    incomplete = example("run-incomplete", [row(0, claim(), "qualified")])
    incomplete["companies"][0]["judgment"]["intent_signals_detail"][0]["judge_verdict"].pop(
        "verification_trace")
    incomplete = seal(incomplete)
    for examples in ([complete, incomplete], [incomplete, complete]):
        splits, manifest = dataset.build(examples)
        assert len(splits["train"] + splits["eval"]) == 1
        assert not splits["analysis"]
        assert (splits["train"] + splits["eval"])[0]["meta"]["run_id"] == complete["run_id"]
        assert manifest["counts"]["duplicate_records_merged"] == 1


def test_same_claim_with_different_fit_dimension_targets_is_excluded():
    first = example("run-one", [row(0, claim(), "wrong_fit")])
    second = example("run-two", [row(0, claim(), "wrong_fit")])
    fit_receipt = second["companies"][0]["judgment"]["verifier_gate_receipts"][0]
    fit_receipt["company_fit_dimensions"] = {"geography": "mismatch"}
    fit_receipt["required_attribute_decision"] = "match"
    fit_receipt["dimension_evidence"] = cited_fit_quote("geography")
    splits, manifest = dataset.build([first, seal(second)])
    assert not any(splits.values())
    assert manifest["counts"]["conflicting_label_groups_excluded"] == 1


def test_signal_cache_source_is_kept_per_signal():
    document = example(rows=[row(0, claim(), "qualified")])
    document["judgment"]["signal_authority_evidence"] = [{
        "company_index": 0, "signal_index": 0,
        "authority": {"source_score_run_id": "older-score-run"}}]
    record = dataset.records_from_example(seal(document))[0]
    assert record["label_provenance"]["judgment_source"] == "fresh"
    assert record["label_provenance"]["signal_sources"] == [{
        "signal_index": 0, "source_score_run_id": "older-score-run", "source": "cached"}]


def test_mixed_scorer_policy_cohorts_fail_closed():
    first = example("run-one", [row(0, claim(), "qualified")])
    second = example("run-two", [row(0, claim("Beta", "beta.com", "beta"), "qualified")])
    second["configuration"]["scorer_policy"]["policy_revision"] = "next"
    with pytest.raises(ValueError, match="mixed_scorer_cohorts"):
        dataset.build([first, seal(second)])


def test_analysis_only_cohort_does_not_block_trainable_cohort():
    first = example("run-one", [row(0, claim(), "qualified")])
    second = example("run-two", [row(0, claim("Beta", "beta.com", "beta"), "qualified")])
    second["configuration"]["scorer_policy"]["policy_revision"] = "next"
    second["companies"][0]["judgment"]["intent_signals_detail"][0]["judge_verdict"].pop(
        "verification_trace")
    splits, manifest = dataset.build([first, seal(second)])
    assert len(splits["train"] + splits["eval"]) == 1
    assert len(splits["analysis"]) == 1
    assert manifest["counts"]["trainable_records_by_evidence_exclusion"] == {
        "missing_primary_signal_source_evidence": 1}


def test_exact_policy_hash_selects_one_cohort(tmp_path, capsys):
    first = example("run-one", [row(0, claim(), "qualified")])
    second = example("run-two", [row(0, claim("Beta", "beta.com", "beta"), "qualified")])
    second["configuration"]["scorer_policy"]["policy_revision"] = "next"
    selected = dataset._hash(first["configuration"]["scorer_policy"])
    splits, manifest = dataset.build([first, seal(second)], dataset.Rules(scorer_policy_hash=selected))
    assert len(splits["train"] + splits["eval"]) == 1
    assert manifest["counts"]["examples_excluded"] == {"outside_scorer_cohort": 1}
    source = tmp_path / "exports"
    source.mkdir()
    for index, document in enumerate((first, second)):
        (source / ("example-%d.json" % index)).write_text(json.dumps(document))
    output = tmp_path / "dataset"
    assert cli.main(["--examples", str(source), "--output", str(output),
                     "--scorer-policy-hash", selected]) == 0
    assert json.loads(capsys.readouterr().out)["examples_excluded"] == {"outside_scorer_cohort": 1}


def test_cli_reports_safe_mixed_cohort_code(tmp_path, capsys):
    first = example("run-one", [row(0, claim(), "qualified")])
    second = example("run-two", [row(0, claim("Beta", "beta.com", "beta"), "qualified")])
    second["configuration"]["scorer_image_digest"] = "sha256:" + "c" * 64
    source = tmp_path / "exports"
    source.mkdir()
    for index, document in enumerate((first, seal(second))):
        (source / ("example-%d.json" % index)).write_text(json.dumps(document))
    output = tmp_path / "dataset"
    assert cli.main(["--examples", str(source), "--output", str(output)]) == 1
    assert capsys.readouterr().err.strip() == "Arena training dataset failed: mixed_scorer_cohorts"
    assert not output.exists()


def test_cli_reads_real_export_above_old_64_mib_limit(tmp_path, capsys):
    source = tmp_path / "large.json"
    payload = json.dumps(example(rows=[row(0, claim(), "qualified")])).encode()
    target_size = 64 * 1024 * 1024 + 1
    with source.open("wb") as stream:
        stream.write(payload)
        remaining = target_size - len(payload)
        while remaining:
            chunk = min(remaining, 1024 * 1024)
            stream.write(b" " * chunk)
            remaining -= chunk
    assert source.stat().st_size == target_size
    output = tmp_path / "dataset"
    assert cli.main(["--examples", str(source), "--output", str(output)]) == 0
    counts = json.loads(capsys.readouterr().out)["records"]
    assert counts["train"] + counts["eval"] == 1


def test_cli_rejects_file_above_bounded_256_mib_limit(tmp_path):
    source = tmp_path / "oversized.json"
    with source.open("wb") as stream:
        stream.truncate(cli.MAX_EXAMPLE_BYTES + 1)
    with pytest.raises(ValueError, match="example_too_large"):
        next(cli._examples([source]))


def test_splits_never_share_a_company_cluster():
    companies = [claim("Company %d" % index, "company%d.com" % index, "company-%d" % index) for index in range(40)]
    examples = [example("run-%d" % index, [row(0, company, "qualified" if index % 2 else "wrong_fit")],
                        submission_id="separate-episode-%d" % index,
                        icp={**ICP, "industry": "Distinct industry %d" % index})
                for index, company in enumerate(companies)]
    # The same company under another name and ICP shares its LinkedIn slug.
    alias = claim("Company Zero Inc", "zero-alias.com", "company-0")
    examples.append(example("run-alias", [row(0, alias, "wrong_fit")],
                            icp={**ICP, "industry": "Fintech"}, submission_id="alias-episode"))
    splits, manifest = dataset.build(examples, dataset.Rules(eval_percent=50))
    clusters = {name: {record["group_keys"]["company_cluster"] for record in splits[name]} for name in ("train", "eval")}
    assert splits["train"] and splits["eval"]
    assert not clusters["train"] & clusters["eval"]
    zero = [record for name in ("train", "eval") for record in splits[name]
            if record["input"]["company"]["company_linkedin"].endswith("/company-0")]
    assert len(zero) == 2 and len({record["group_keys"]["company_cluster"] for record in zero}) == 1


def test_manifest_is_deterministic_and_records_permission_status():
    examples = [example("run-%d" % index, [row(0, claim("C%d" % index, "c%d.com" % index, "c-%d" % index),
                                                "qualified")]) for index in range(6)]
    first = dataset.build(examples)
    second = dataset.build(list(reversed(examples)))
    assert first == second
    manifest = first[1]
    assert manifest["training_permission"] == dataset.TRAINING_PERMISSION
    assert manifest["rules"] == {"eval_percent": 20, "seed": "arena-agent-steps-v1",
                                 "production_rounds_only": True, "scorer_image_digest": None,
                                 "scorer_policy_hash": None, "eval_mode": "company_and_icp",
                                 "split_grouping": "shared_source_episode_company_icp_request_v1"}
    other_seed = dataset.build(examples, dataset.Rules(seed="other"))[1]
    assert other_seed["dataset_version"] != manifest["dataset_version"]


def test_real_exporter_output_produces_checked_labels():
    from scripts.export_arena_training import export_run
    from tests.lab_arena.training_export_signal_test import _CompanyExportStore, _add_frozen_catalog, _mixed_fit_fixture
    from tests.lab_arena.training_export_test import save_input

    values = _mixed_fit_fixture()
    judge, document = _add_frozen_catalog(values)
    save_input(values["objects"], judge["run_id"], "score", document)
    exported = export_run(_CompanyExportStore(values), values["objects"], values["run_id"])
    records = dataset.records_from_example(exported)
    assert [record["label"]["class"] for record in records] == ["qualified", "wrong_fit"]
    assert records[0]["label"]["primary_intent_verified"] is True
    pages = [item for item in records[0]["input"]["source_evidence"]
             if item["content_kind"] == "retained_page_excerpt"]
    assert pages[0]["text"] == "Acme announces a new product launch for its customers."
    assert records[0]["label_provenance"]["signal_sources"] == [{
        "signal_index": 0, "source_score_run_id": "judge:source", "source": "cached"}]
    assert [item["content_kind"] for item in records[1]["input"]["source_evidence"]] == [
        "company_identity_observation"]
    assert records[0]["input"]["icp_source"] == "input_snapshot"
    assert "verified_example_company" not in json.dumps(records[0]["input"])
    # The shared fixture's judge input differs from its frozen context. A judge
    # that saw a different context cannot supply a label; a consistent one can.
    assert "judge_input_context_mismatch" in exported["completeness"]["incomplete_reasons"]
    assert dataset.example_exclusion(exported, dataset.Rules()) == "input_conflict"
    consistent = copy.deepcopy(exported)
    consistent["completeness"]["incomplete_reasons"].remove("judge_input_context_mismatch")
    assert dataset.example_exclusion(consistent, dataset.Rules()) == "example_hash_mismatch"
    assert dataset.example_exclusion(seal(consistent), dataset.Rules()) is None
    splits, manifest = dataset.build([consistent])
    assert not splits["train"] and not splits["eval"]
    assert sorted(record["label"]["class"] for record in splits["analysis"]) == ["qualified", "wrong_fit"]
    assert manifest["counts"]["trainable_records_by_evidence_exclusion"] == {
        "missing_company_fit_source_evidence": 1, "missing_wrong_fit_source_evidence": 1}


def test_cli_writes_a_new_private_dataset(tmp_path, capsys):
    source = tmp_path / "exports"
    source.mkdir()
    for index in range(4):
        document = example("run-%d" % index, [row(0, claim("C%d" % index, "c%d.com" % index, "c-%d" % index),
                                                   "qualified")])
        (source / ("example-%d.json" % index)).write_text(json.dumps(document))
    output = tmp_path / "dataset"
    assert cli.main(["--examples", str(source), "--output", str(output)]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["training_permission"] == "confirmed"
    assert sum(summary["records"].values()) == 4
    for name in ("train.jsonl", "eval.jsonl", "analysis.jsonl", "manifest.json"):
        assert stat.S_IMODE((output / name).stat().st_mode) == 0o600
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["dataset_version"] == summary["dataset_version"]
    # An existing dataset is never replaced or removed.
    assert cli.main(["--examples", str(source), "--output", str(output)]) == 1
    assert json.loads((output / "manifest.json").read_text()) == manifest


def test_cli_removes_its_partial_output_after_a_failed_write(tmp_path, monkeypatch, capsys):
    source = tmp_path / "exports"
    source.mkdir()
    (source / "example.json").write_text(json.dumps(example(rows=[row(0, claim(), "qualified")])))
    output = tmp_path / "dataset"
    write = cli._write_private

    def fail_on_manifest(path, text):
        if path.name == "manifest.json":
            raise OSError("disk full")
        write(path, text)

    monkeypatch.setattr(cli, "_write_private", fail_on_manifest)
    assert cli.main(["--examples", str(source), "--output", str(output)]) == 1
    assert capsys.readouterr().err.strip() == "Arena training dataset failed: OSError"
    assert not output.exists()
    monkeypatch.setattr(cli, "_write_private", write)
    assert cli.main(["--examples", str(source), "--output", str(output)]) == 0


@pytest.mark.parametrize("cutoff", ["2026-02-30", "2026-1-01", "", "2026-10-18T00:00:00"])
def test_temporal_cutoff_rejects_invalid_dates(cutoff):
    with pytest.raises(ValueError, match="YYYY-MM-DD"):
        dataset.Rules(eval_after=cutoff)


def test_temporal_boundary_and_company_purge_and_missing_dates():
    docs = [example("old-shared", [row(0, claim(), "qualified")], evaluation_date="2026-10-17",
                    submission_id="old-episode"),
            example("future-shared", [row(0, claim(), "qualified")], evaluation_date="2026-10-19",
                    submission_id="future-episode"),
            example("boundary", [row(0, claim("B", "b.com", "b"), "wrong_fit")],
                    submission_id="boundary-episode", icp={**ICP, "industry": "Separate industry"}),
            example("missing", [row(0, claim("M", "m.com", "m"), "qualified")],
                    evaluation_date=None, submission_id="missing-episode"),
            example("invalid", [row(0, claim("I", "i.com", "i"), "qualified")],
                    evaluation_date="2026-02-30", submission_id="invalid-episode")]
    # This independent company needs its own evidence, rather than the generic
    # fixture's shared Acme quotes and intent page.
    boundary_judgment = docs[2]["companies"][0]["judgment"]
    boundary_judgment["intent_signals_detail"] = None
    for detail in boundary_judgment["verifier_gate_receipts"][0]["dimension_evidence"].values():
        detail["web_evidence"] = {"url": "https://b.com/products",
                                  "quote": "B sells industrial robots, not software."}
    seal(docs[2])
    splits, manifest = dataset.build(docs, dataset.Rules(eval_after="2026-10-18"))
    assert [r["meta"]["run_id"] for r in splits["train"]] == ["boundary"]
    assert [r["meta"]["run_id"] for r in splits["eval"]] == ["future-shared"]
    reasons = {r["meta"]["run_id"]: r["selection_exclusion"] for r in splits["analysis"]}
    assert reasons == {"old-shared": "temporal_group_purged_from_train",
                       "missing": "temporal_date_missing_or_invalid", "invalid": "temporal_date_missing_or_invalid"}
    checks = manifest["evaluation_checks"]
    assert checks["split_viable"]
    assert checks["train_eval_group_overlap_counts"]["company_cluster"] == 0
    assert checks["date_ranges"]["eval"]["min"] == "2026-10-19"


def test_combined_icp_groups_merge_transitive_company_aliases():
    docs = []
    for index, industry in enumerate(("Software", "Software", "Fintech", "Fintech")):
        doc = example("group-%d" % index,
                      [row(0, claim("C%d" % index, "c%d.com" % index, "c%d" % index), "qualified")],
                      icp={**ICP, "industry": industry})
        if index in (1, 2):
            doc["companies"][0]["judgment"]["company_identity_alias_keys"] = ["verified:bridge"]
        docs.append(seal(doc))
    splits, manifest = dataset.build(docs, dataset.Rules(eval_mode="company_and_icp", eval_percent=50))
    assert len(splits["train"] + splits["eval"]) == 4
    assert not (splits["train"] and splits["eval"])
    assert manifest["evaluation_checks"]["split_viable"] is False
    assert manifest["evaluation_checks"]["train_eval_group_overlap_counts"]["icp_fingerprint"] == 0
    assert dataset.build(docs, dataset.Rules(eval_mode="company_and_icp")) == dataset.build(
        reversed(docs), dataset.Rules(eval_mode="company_and_icp"))


def test_qualification_keeps_all_companies_and_retries_in_one_episode_split():
    documents = []
    for attempt in (1, 2):
        rows = [row(index, claim("Company%d" % index, "company%d.example" % index,
                                 "company%d" % index), "qualified")
                for index in range((attempt - 1) * 10, attempt * 10)]
        documents.append(example("retry-%d" % attempt, rows, attempt=attempt,
                                 assignment_id="same-original-episode"))
    original = copy.deepcopy(documents)
    original_records = {record["record_id"]: dataset._hash({key: record[key] for key in ("input", "label")})
                        for document in documents for record in dataset.records_from_example(document)}
    splits, manifest = dataset.build(documents)
    assert not (splits["train"] and splits["eval"])
    assert len(splits["train"] + splits["eval"]) == 20
    assert manifest["evaluation_checks"]["train_eval_group_overlap_counts"]["episode"] == 0
    assert dataset.build(reversed(documents)) == (splits, manifest)
    assert documents == original
    assert all(dataset._hash({key: record[key] for key in ("input", "label")}) == original_records[record["record_id"]]
               for records in splits.values() for record in records)


def test_episode_union_preserves_aliases_and_deduplicated_episode_membership():
    first = example("episode-one", [row(0, claim(), "qualified"),
                    row(1, claim("OnlyFirst", "onlyfirst.example", "onlyfirst"), "qualified")],
                    submission_id="episode-one")
    duplicate = example("episode-two", [row(0, claim(), "qualified"),
                        row(1, claim("OnlySecond", "onlysecond.example", "onlysecond"), "wrong_fit")],
                        submission_id="episode-two")
    duplicate["companies"][0]["judgment"]["company_identity_alias_keys"] = ["verified:link-to-third"]
    third = example("episode-three", [row(0, claim("Alias", "third.example", "third"), "qualified"),
                    row(1, claim("OnlyThird", "onlythird.example", "onlythird"), "fit_unproven")],
                    submission_id="episode-three")
    third["companies"][0]["judgment"]["company_identity_alias_keys"] = ["verified:link-to-third"]
    documents = [first, seal(duplicate), seal(third)]
    splits, manifest = dataset.build(documents)
    assert manifest["counts"]["duplicate_records_merged"] == 1
    assert len(splits["train"] + splits["eval"]) == 5
    assert not (splits["train"] and splits["eval"])


@pytest.mark.parametrize("field,value", [
    ("round_id", None), ("submission_id", ""), ("stage", None),
    ("stage", True), ("icp_position", None), ("icp_position", False),
])
def test_qualification_without_proved_episode_identity_is_analysis_only(field, value):
    document = example(rows=[row(0, claim(), "qualified")], **{field: value})
    splits, manifest = dataset.build([document], dataset.Rules(production_rounds_only=False))
    assert not splits["train"] and not splits["eval"]
    assert splits["analysis"][0]["selection_exclusion"] == "episode_identity_unverified"
    assert splits["analysis"][0]["label"]["class"] == "qualified"
    assert manifest["counts"]["trainable_records_by_evidence_exclusion"] == {"episode_identity_unverified": 1}


def test_episode_overlap_is_reported_even_when_company_overlap_is_zero():
    records = dataset.records_from_example(example(rows=[
        row(0, claim(), "qualified"),
        row(1, claim("Other", "other.example", "other"), "qualified"),
    ]))
    for index, record in enumerate(records):
        record["group_keys"]["company_cluster"] = "separate-%d" % index
    checks = dataset.evaluation_checks({"train": [records[0]], "eval": [records[1]], "analysis": []}, dataset.Rules())
    assert checks["train_eval_group_overlap_counts"]["company_cluster"] == 0
    assert checks["train_eval_group_overlap_counts"]["episode"] == 1
    assert checks["split_viable"] is False
    assert "group_overlap" in checks["insufficient_split_reasons"]


def test_dedup_prefers_a_complete_record_with_proved_episode_identity():
    valid = example("valid", [row(0, claim(), "qualified")])
    invalid = example("episode-invalid", [row(0, claim(), "qualified")], stage=None)
    valid_record = dataset.records_from_example(valid)[0]
    invalid_record = dataset.records_from_example(invalid)[0]
    assert invalid_record["record_id"] < valid_record["record_id"]
    original = copy.deepcopy([valid, invalid])
    splits, manifest = dataset.build([valid, invalid])
    retained = splits["train"] + splits["eval"]
    assert len(retained) == 1 and not splits["analysis"]
    assert retained[0]["record_id"] == valid_record["record_id"]
    for key in ("input", "label"):
        assert dataset._hash(retained[0][key]) == dataset._hash(valid_record[key])
    assert [valid, invalid] == original
    assert manifest["counts"]["duplicate_records_merged"] == 1
    assert dataset.build([invalid, valid]) == (splits, manifest)


def test_dedup_still_requires_complete_evidence_and_valid_episode_together():
    valid_incomplete = example("valid", [row(0, claim(), "qualified")])
    valid_incomplete["companies"][0]["judgment"]["intent_signals_detail"][0]["judge_verdict"].pop("verification_trace")
    seal(valid_incomplete)
    invalid_complete = example("invalid", [row(0, claim(), "qualified")], stage=None)
    valid_complete = example("complete", [row(0, claim(), "qualified")])
    splits, _ = dataset.build([valid_incomplete, invalid_complete, valid_complete])
    retained = splits["train"] + splits["eval"]
    assert len(retained) == 1 and not splits["analysis"]
    expected = dataset.records_from_example(valid_complete)[0]
    assert retained[0]["record_id"] == expected["record_id"]
    assert retained[0]["input"] == expected["input"]
    assert retained[0]["label"] == expected["label"]
    incomplete_only, _ = dataset.build([valid_incomplete, invalid_complete])
    assert not incomplete_only["train"] and not incomplete_only["eval"]
    assert len(incomplete_only["analysis"]) == 1


@pytest.mark.parametrize("excluded", [False, True])
def test_builder_releases_previous_source_before_requesting_next_example(excluded):
    import weakref

    class SourceExample(dict):
        pass

    previous = None

    def documents():
        nonlocal previous
        for index in range(2):
            if previous is not None:
                assert previous() is None
            document = SourceExample(example(
                "stream-%d" % index, [row(0, claim(), "qualified")],
                round_status="stage2" if excluded else "published"))
            previous = weakref.ref(document)
            yield document
            del document

    splits, manifest = dataset.build(documents())
    assert previous() is None
    assert manifest["counts"]["examples_used"] == (0 if excluded else 2)
    assert len(splits["train"] + splits["eval"]) == (0 if excluded else 1)


def test_unproved_episode_does_not_add_a_trainable_scorer_cohort():
    valid = example("cohort-a", [row(0, claim(), "qualified")])
    other = example("cohort-b", [row(0, claim("Other", "other.example", "other"), "qualified")], stage=None)
    other["configuration"]["scorer_image_digest"] = "sha256:" + "c" * 64
    seal(other)
    splits, _ = dataset.build([valid, other])
    assert len(splits["train"] + splits["eval"]) == 1
    assert len(splits["analysis"]) == 1
    assert splits["analysis"][0]["selection_exclusion"] == "episode_identity_unverified"
    other["stage"] = 1
    seal(other)
    with pytest.raises(ValueError, match="mixed_scorer_cohorts"):
        dataset.build([valid, other])


def test_episode_links_from_deduplicated_records_preserve_temporal_purge():
    shared = claim()
    bridge = claim("Bridge", "bridge.example", "bridge")
    docs = [
        example("past-one", [row(0, shared, "qualified"),
                row(1, claim("First", "first.example", "first"), "wrong_fit")], submission_id="one"),
        example("past-two", [row(0, shared, "qualified"), row(1, bridge, "qualified")], submission_id="two"),
        example("future", [row(0, bridge, "qualified"),
                row(1, claim("Future", "future.example", "future"), "fit_unproven")],
                round_id="arena-2026-10-19", evaluation_date="2026-10-19", submission_id="three"),
    ]
    splits, manifest = dataset.build(docs, dataset.Rules(eval_after="2026-10-18"))
    assert not splits["train"]
    assert len(splits["eval"]) == 2
    assert all(record["input"]["evaluation_date"] == "2026-10-19" for record in splits["eval"])
    assert len(splits["analysis"]) == 3
    assert {record["selection_exclusion"] for record in splits["analysis"]} == {"temporal_group_purged_from_train"}
    assert manifest["counts"]["duplicate_records_merged"] == 1


def test_temporal_icp_purge_does_not_move_old_records_into_eval():
    docs = [example("past", [row(0, claim(), "qualified")], submission_id="past-episode"),
            example("future", [row(0, claim("B", "b.com", "b"), "qualified")],
                    evaluation_date="2026-10-19", submission_id="future-episode")]
    splits, manifest = dataset.build(docs, dataset.Rules(eval_mode="company_and_icp", eval_after="2026-10-18"))
    assert not splits["train"]
    assert splits["analysis"][0]["meta"]["run_id"] == "past"
    assert splits["eval"][0]["meta"]["run_id"] == "future"
    assert manifest["evaluation_checks"]["insufficient_split_reasons"] == ["empty_train"]


def test_review_is_deterministic_stratified_and_does_not_edit_originals():
    docs = [example("review-%d" % i, [row(0, claim("C%d" % i, "c%d.com" % i, "c%d" % i), kind)])
            for i, kind in enumerate(("qualified", "wrong_fit", "fit_unproven", "exhausted"))]
    splits, manifest = dataset.build(docs)
    before = copy.deepcopy(splits)
    review, summary = dataset.review_sample(splits, 10)
    assert (review, summary) == dataset.review_sample(dict(reversed(list(splits.items()))), 10)
    assert summary["selected"] == summary["covered_strata"] == 4
    assert {r["original_label"]["class"] for r in review} == {
        "qualified", "wrong_fit", "insufficient_evidence", "provider_error"}
    originals = {r["record_id"]: r for records in splits.values() for r in records}
    for item in review:
        assert item["record_hash"] == dataset._hash(originals[item["record_id"]])
        assert item["human_review_status"] == "unreviewed"
        assert item["reviewed_label"] is item["review_reason"] is item["reviewer"] is None
        assert "input" not in item
    review[0]["original_label"]["class"] = "edited"
    review[0]["input_provenance"]["run_id"] = "edited"
    assert splits == before
    assert manifest["rules"] == dataset.build(docs, dataset.Rules())[1]["rules"]


def test_review_uses_freshly_verified_hashes_and_rejects_subsequent_edits(monkeypatch):
    from lab_arena import training_curation

    docs = [example(str(i), [row(0, claim(f"C{i}", f"c{i}.com", f"c{i}"), "qualified")])
            for i in range(6)]
    splits, manifest = dataset.build(docs)
    curation = training_curation.flag_manifest(splits, manifest["dataset_version"])
    rows = [item for records in splits.values() for item in records]
    digest = dataset.contracts.document_hash
    calls = []

    def count(value):
        if any(value is record for record in rows):
            calls.append(value["record_id"])
        return digest(value)

    monkeypatch.setattr(dataset.contracts, "document_hash", count)
    review, _ = training_curation.review_sample(splits, 3, manifest, curation)
    assert len(review) == 3
    assert sorted(calls) == sorted(record["record_id"] for record in rows)
    expected = {record["record_id"]: digest(record) for record in rows}
    assert all(item["record_hash"] == expected[item["record_id"]] for item in review)
    rows[0]["input"]["company"]["company_name"] = "changed"
    with pytest.raises(ValueError, match="curation_split_mismatch"):
        training_curation.review_sample(splits, 3, manifest, curation)


def test_review_preserves_stable_order_when_ranks_tie(monkeypatch):
    rows = [row(i, claim(f"C{i}", f"c{i}.com", f"c{i}"), "qualified") for i in range(4)]
    records = dataset.records_from_example(example(rows=rows))
    records[1]["record_id"] = records[0]["record_id"]
    digest = dataset._hash
    monkeypatch.setattr(dataset, "_hash", lambda value: "tied" if isinstance(value, list) else digest(value))
    review, _ = dataset.review_sample({"train": records}, len(records))
    assert [item["record_hash"] for item in review] == [digest(record) for record in records]
    assert dataset.review_sample({"train": records}, 0)[0] == []


def test_review_cli_private_and_cleanup(tmp_path, monkeypatch, capsys):
    source = tmp_path / "source.json"
    source.write_text(json.dumps(example(rows=[row(0, claim(), "qualified")])))
    output = tmp_path / "dataset"
    args = ["--examples", str(source), "--output", str(output), "--review-sample-size", "2"]
    write = cli._write_private
    def fail_review(path, text):
        if path.name == "review.jsonl":
            raise OSError("private evidence must not appear")
        write(path, text)
    monkeypatch.setattr(cli, "_write_private", fail_review)
    assert cli.main(args) == 1
    assert not output.exists()
    assert "private evidence" not in capsys.readouterr().err
    monkeypatch.setattr(cli, "_write_private", write)
    assert cli.main(args) == 0
    assert stat.S_IMODE((output / "review.jsonl").stat().st_mode) == 0o600
    assert json.loads((output / "manifest.json").read_text())["review_sample"]["selected"] == 1
