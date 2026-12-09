"""Fresh native grading of collection research with the frozen Arena scorer."""

from __future__ import annotations

from copy import deepcopy
import io
import json
import os
from pathlib import Path
import tempfile
import threading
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
JUDGE_FRAME = {
    "operation_id": "openrouter.chat", "action_sequence": 0, "timeout_ms": 60000,
    "parameters": {"model": MODEL, "messages": [{"role": "user", "content": "Judge."}], "max_tokens": 64},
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


def breakdown(index, *, qualified=False, fit="match", failure_class=None, duplicate=False, reason=""):
    receipt = {"gate": "company_fit", "decision": fit}
    if failure_class:
        receipt["failure_class"] = failure_class
    return {
        "company_index": index, "final_score": 80.0 if qualified else 0.0,
        "company_identity_key": f"domain:acme{index}.com",
        "company_identity_alias_keys": [f"domain:acme{index}.com"],
        "company_qualified": qualified, "duplicate_company": duplicate,
        "failure_reason": reason, "verifier_gate_receipts": [receipt],
        "intent_signals_detail": [],
    }


def grade_document(lease, breakdowns):
    return scoring.build_scoring_output(lease["scored_run_id"], breakdowns)


def fake_broker(budget=1_000_000, responses=None):
    def build(lease, configuration):
        return grading.PlatformGradeBroker(
            lease, configuration, keys=bt.HOST_KEYS, price_table=bt.price_table(),
            transport=bt.FakeTransport(responses or [(200, JUDGE_RESPONSE)]),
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


def _classes(delivered, breakdowns):
    case = grading_case()
    lease = grading.build_grade_lease(case, delivered, job_id="job-1")
    out = grading.validate_grade_output(lease, case, delivered, grade_document(lease, breakdowns))
    classes = grading.company_classes(case, delivered, out)
    return classes, grading.checked_from_classes(case, delivered, classes)


def _status(checked):
    return training_status(dict(checked["checks"], answered=True, shape=True, privacy=True,
                                training_split=True, complete_authorized_research_capture=True))


@pytest.mark.parametrize("item,label,status", [
    (dict(qualified=True), "qualified", "accepted"),
    (dict(fit="mismatch"), "wrong_fit", "code_rejected"),
    (dict(fit="unavailable", failure_class="insufficient_fit_evidence"), "insufficient_evidence", "code_rejected"),
    (dict(fit="unavailable", failure_class="model_contract_incompatible"), "invalid_submission", "code_rejected"),
    (dict(reason="company_linkedin_required_or_invalid"), "invalid_submission", "code_rejected"),
    (dict(fit="unavailable"), "provider_error", None),
    (dict(fit="unavailable", failure_class="company_verification_exhausted"), "provider_error", None),
    (dict(), "insufficient_evidence", "code_rejected"),  # No verified primary intent.
])
def test_native_classes_map_to_training_status(item, label, status):
    classes, checked = _classes(companies(), [breakdown(0, **item)])
    assert classes[0]["class"] == label
    assert classes[0]["covered"] is (status is not None)
    assert checked["checks"]["native_coverage"] is (status is not None)
    assert _status(checked) == status


def test_duplicate_company_is_a_determination_and_rejected():
    delivered = companies(2)
    classes, checked = _classes(delivered, [breakdown(0, qualified=True), breakdown(1, duplicate=True)])
    assert [c["class"] for c in classes] == ["qualified", "duplicate"]
    assert _status(checked) == "code_rejected"


def test_size_band_outside_icp_is_rejected_but_unknown_size_is_unverified():
    outside = companies(1, employee_count="1,001-5,000")
    classes, checked = _classes(outside, [])
    assert (classes[0]["class"], classes[0]["covered"]) == ("size_outside_icp", True)
    assert _status(checked) == "code_rejected"
    unknown = companies(1, employee_count="")
    classes, checked = _classes(unknown, [])
    assert (classes[0]["class"], classes[0]["sub_reason"], classes[0]["covered"]) == (
        "bucket_skipped", "employee_size_unknown", False)
    assert _status(checked) is None


def test_new_company_with_no_historical_label_can_be_accepted():
    case = grading_case(labels={contracts.document_hash({"company_name": "Old"}): {"class": "qualified"}})
    delivered = companies(1, company_name="Brand New Co")
    checked, record = grading.run_grade(
        case, delivered,
        scripted_channel({"type": "grade_result", "document": grade_document(
            grading.build_grade_lease(case, delivered, job_id="job-1"), [breakdown(0, qualified=True)])}),
        job_id="job-1", broker_factory=fake_broker(),
    )
    assert record["classes"][0]["class"] == "qualified" and "error" not in record
    assert _status(checked) == "accepted"
    assert json.loads(checked["reference_answer"]) == [
        {"company": "Brand New Co", "class": "qualified", "sub_reason": None}]


# -- relay, budget and failure ------------------------------------------------


def test_relayed_grade_calls_are_platform_funded_and_ledgered():
    case, delivered = grading_case(), companies()
    lease = grading.build_grade_lease(case, delivered, job_id="job-1")
    channel = scripted_channel(
        {"type": "grade_provider", "frame": JUDGE_FRAME},
        {"type": "grade_result", "document": grade_document(lease, [breakdown(0, qualified=True)])},
    )
    checked, record = grading.run_grade(case, delivered, channel, job_id="job-1", broker_factory=fake_broker())
    assert _status(checked) == "accepted"
    ledger = record["ledger"]
    assert ledger["funding_source"] == "host" and ledger["committed_microusd"] == 20
    assert [e["entry_kind"] for e in ledger["entries"]] == ["reservation", "dispatch", "settlement"]
    channel[1].seek(0)
    start, answer = receive(channel[1]), receive(channel[1])
    assert start == {"type": "grade_start", "lease": lease}
    assert answer["type"] == "grade_provider_result"
    assert answer["document"]["call"]["funding_source"] == "host"
    text = json.dumps(record)
    assert bt.HOST_KEYS["openrouter"] not in text and "Bearer" not in text


def test_budget_cap_stops_the_grade_and_leaves_the_job_unverified():
    case, delivered = grading_case(), companies()
    lease = grading.build_grade_lease(case, delivered, job_id="job-1")
    channel = scripted_channel(
        {"type": "grade_provider", "frame": JUDGE_FRAME},
        {"type": "grade_result", "document": grade_document(lease, [breakdown(0, qualified=True)])},
    )
    checked, record = grading.run_grade(case, delivered, channel, job_id="job-1", broker_factory=fake_broker(budget=1))
    assert record["error"] == "grade_budget_exhausted"
    assert record["ledger"]["committed_microusd"] == 0 and record["ledger"]["budget_exhausted"]
    assert checked["checks"]["native_coverage"] is False and _status(checked) is None


@pytest.mark.parametrize("events,code", [
    ([{"type": "grade_error", "code": "judge_timeout"}], "worker_judge_timeout"),
    ([{"type": "research_result"}], "grade_protocol"),
])
def test_grade_failure_finishes_the_job_unverified(events, code):
    checked, record = grading.run_grade(
        grading_case(), companies(), scripted_channel(*events), job_id="job-1", broker_factory=fake_broker())
    assert record["error"] == code
    assert checked["checks"]["native_coverage"] is False and _status(checked) is None


def test_unavailable_platform_keys_leave_the_job_unverified():
    def missing(lease, configuration):
        raise grading.GradeUnavailable("platform_keys_unavailable")

    checked, record = grading.run_grade(
        grading_case(), companies(), scripted_channel(), job_id="job-1", broker_factory=missing)
    assert record["error"] == "platform_keys_unavailable" and _status(checked) is None


def test_persisted_grade_artifacts_round_trip(tmp_path):
    from lab_arena.collection_workflow import read_artifact
    from lab_arena.service import LocalObjectStore

    case, delivered = grading_case(), companies()
    lease = grading.build_grade_lease(case, delivered, job_id="job-1")
    _, record = grading.run_grade(
        case, delivered,
        scripted_channel({"type": "grade_result", "document": grade_document(lease, [breakdown(0, qualified=True)])}),
        job_id="job-1", broker_factory=fake_broker())
    objects = LocalObjectStore(tmp_path)
    refs = grading.persist_grade(objects, "batch-1", "job-1", record)
    assert set(refs) == {"lease", "output", "classes", "ledger", "transcript", "summary"}
    summary = read_artifact(objects, "batch-1", "job-1", "research-grade-summary", refs["summary"], 1 << 20)
    assert summary["grader"] == grading.GRADER and summary["platform_cost_microusd"] == 0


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
    assert grading.grade_budget({}) == grading.DEFAULT_BUDGET_MICROUSD
    assert grading.grade_budget({grading.BUDGET_ENV: "250000"}) == 250000


# -- Primary worker protocol --------------------------------------------------


def test_worker_grade_round_trip_with_fake_scorer_sandbox(monkeypatch):
    from scripts import collection_research_worker as worker

    case, delivered = grading_case(), companies()
    with tempfile.TemporaryDirectory(prefix="g", dir="/tmp") as short:
        root = Path(short)
        rootfs = root / "img" / "rootfs"
        rootfs.mkdir(parents=True)
        (rootfs.parent / ".exported").write_text(DIGEST)
        config = SimpleNamespace(rootfs=rootfs, image_digest=DIGEST, work_dir=root)
        seen = {}

        class Sandbox:
            def run_icp(self, spec):
                document = json.loads((spec.input_dir / runtime.INPUT_FILE_NAME).read_bytes())
                seen.update(entry=spec.entry_command, wall=spec.wall_clock_seconds,
                            trusted=spec.extra_environment.get(shim.TRUSTED_SCORER_ENV),
                            companies=document["companies"])
                monkeypatch.setenv(shim.WORKER_SOCKET_ENV, str(spec.socket_path))
                status, _, body = shim.dispatch("openrouter.chat", JUDGE_FRAME["parameters"], 60000)
                seen["judge"] = (status, json.loads(body)["choices"][0]["message"]["content"])
                result = grade_document(lease, [breakdown(0, qualified=True)])
                return runtime.SandboxResult(
                    exit_code=0, timed_out=False, stdout=b"", stderr=b"", stdout_truncated=False,
                    stderr_truncated=False, wall_seconds=1.0, cpu_seconds=1.0, max_rss_bytes=0,
                    output_bytes=json.dumps(result).encode(), output_path="")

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
    assert seen["wall"] == 900 and seen["companies"] == delivered
    assert seen["judge"] == (200, "match")
    assert record["classes"][0]["class"] == "qualified" and _status(checked) == "accepted"
    assert record["ledger"]["committed_microusd"] == 20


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
