"""Fresh native grade of delivered research companies with the frozen Arena scorer.

The gateway builds a score-lease-shaped document from the frozen case's
original round configuration, the Primary validator runs the pinned scorer image
on it, and every judge provider call returns here to a platform-funded broker.
That broker has its own bounded ledger. It never touches the miner's collection
broker, vault, keys, settlement or ledger, so grading spend cannot enter miner
reimbursement or reward targets.
"""

from __future__ import annotations

import hashlib
import json
import os
import secrets
import shlex
import threading
import time
from datetime import datetime, timezone

from lab_arena import contracts
from lab_arena.collection_research import encode, receive, send

GRADER = "native_fresh_company_grade_v1"
GRADE_SECONDS = 1800
MAX_GRADE_EVENTS = 4000
MAX_GRADE_TRACE_BYTES = 128 * 1024 * 1024
# As Arena retries a score run on judge_error or judge_timeout up to attempt 3,
# all within the single grade deadline, ledger, quotas and dollar cap. Both the
# worker's no-output codes and the scorer's own failure documents count.
MAX_GRADE_ATTEMPTS = 3
RETRYABLE_WORKER_CODES = frozenset({"worker_judge_error", "worker_judge_timeout"})
BUDGET_ENV = "LAB_ARENA_RESEARCH_GRADE_BUDGET_MICROUSD"
# A runaway-spend guard on settled plus in-flight reservations, not a work
# limit. Arena bounds a score run's work with per-provider call quotas, and the
# ledger applies the frozen round's same quotas. Single worst-case judge
# reservations can be ~0.5 USD, so this cap stays well above one grade's need.
# The cap applied is min(this ceiling or its env override, the round's
# scoring_cap_microusd).
DEFAULT_BUDGET_MICROUSD = 10_000_000
QUOTA_PROVIDERS = ("scrapingdog", "deepline", "openrouter")
SECRET_ID_ENV = "LEADPOET_GATEWAY_ENV_SECRET_ID"
DEFAULT_SECRET_ID = "leadpoet/prod/gateway/env"
PLATFORM_KEY_ENV = {
    "openrouter": "LAB_ARENA_OPENROUTER_API_KEY",
    "deepline": "LAB_ARENA_DEEPLINE_API_KEY",
    "scrapingdog": "LAB_ARENA_SCRAPINGDOG_API_KEY",
}
# Arena SN71 identity for research-scoped company cache keys. The round id is
# research-specific, so these keys can never collide with an Arena round.
RESEARCH_NETUID = 71

# Terminal determinations of the frozen scorer. A company in one of these
# classes was graded: either qualified or a definite failure of the ICP.
QUALIFIED = "qualified"
SIZE_OUTSIDE_ICP = "size_outside_icp"
# Classes the scorer decides by its own deterministic rules, before or without
# a judge call: a duplicate identity, a model or claim contract rejection, and
# a submitted size band outside the ICP. They carry no source evidence, so they
# skip the evidence gate. The gateway recomputes each one it accepts without a
# judge call (see bind_judge_calls); any other is held to the judge binding.
DETERMINISTIC_CLASSES = frozenset({"duplicate", "invalid_submission", SIZE_OUTSIDE_ICP})
COVERED_CLASSES = frozenset({
    QUALIFIED, "wrong_fit", "insufficient_evidence", "duplicate",
    "invalid_submission", "contact_failed", SIZE_OUTSIDE_ICP,
})
# Everything else (provider_error, unjudged, unclassified, outside_scored_slice
# and a bucket skip without a known size band) means no determination.


class GradeUnavailable(Exception):
    """The fresh grade could not run or its result is not bound to the inputs."""

    def __init__(self, code):
        super().__init__(code)
        self.code = code


def grade_ids(job_id):
    return {
        "scored_run_id": f"research-grade:{job_id}",
        "run_id": f"research-grade-score:{job_id}",
    }


# -- frozen case ----------------------------------------------------------------


def grading_inputs(raw, ref):
    """What a score lease needs from the case's original Arena run and round."""
    from lab_arena import training_dataset

    configuration = training_dataset.label_scorer_configuration(raw)
    if (
        contracts.document_hash(configuration.get("scorer_policy") or {}) != ref["scorer_policy_hash"]
        or configuration.get("scorer_image_digest") != ref["scorer_image_digest"]
        or not isinstance(raw.get("icp"), dict)
    ):
        raise ValueError("frozen research scorer differs from the case index")
    return {
        "configuration": json.loads(encode(configuration)),
        "evaluation_icp": json.loads(encode(raw["icp"])),
        "network_name": str(raw.get("arena_network_name") or "finney"),
    }


def _frozen(case):
    grading = case.get("grading")
    ref = case.get("reference") or {}
    if not isinstance(grading, dict):
        raise GradeUnavailable("frozen_grading_inputs_missing")
    configuration = grading["configuration"]
    if (
        contracts.document_hash(configuration.get("scorer_policy") or {}) != ref.get("scorer_policy_hash")
        or configuration.get("scorer_image_digest") != ref.get("scorer_image_digest")
    ):
        raise GradeUnavailable("frozen_scorer_mismatch")
    return grading, configuration


# -- lease ----------------------------------------------------------------------


def build_grade_lease(case, companies, *, job_id):
    """Build the score lease handle_claim would issue for these delivered companies."""
    from lab_arena import (
        company_judgments, contact_policy, intent_details_policy,
        provider_observations, scoring, service,
    )

    grading, configuration = _frozen(case)
    if contact_policy.enabled(configuration):
        raise GradeUnavailable("contact_policy_unsupported")
    ids = grade_ids(job_id)
    policy = contracts.validate_scorer_policy(configuration["scorer_policy"])
    lease = {
        "run_id": ids["run_id"],
        "assignment_id": ids["run_id"],
        "kind": "score",
        "scored_run_id": ids["scored_run_id"],
        "icp_position": 0,
        "stage": 1,
        "attempt": 1,
        "icp": service.lease_icp(grading["evaluation_icp"], configuration),
        "evaluation_date": str(case["evaluation_date"]),
    }
    lease.update(service.frozen_lease_policy_fields(
        configuration, kind="score", capture_configuration={},
    ))
    if lease["image_digest"] != case["reference"]["scorer_image_digest"]:
        raise GradeUnavailable("frozen_scorer_mismatch")
    if intent_details_policy.enabled(configuration) and provider_observations.enabled(policy):
        # Research provider traffic is not authenticated Arena ledger evidence.
        # The scorer receives the empty authenticated observation set.
        lease["icp"] = provider_observations.scoring_icp(lease["icp"], policy, [])
    lease["scored_output"] = {"companies": json.loads(encode(companies))}
    lease["scorer_policy"] = configuration["scorer_policy"]
    if company_judgments.enabled(configuration) and companies:
        scoring_input = scoring.build_scoring_input(
            scored_run_id=ids["scored_run_id"], icp=lease["icp"], companies=companies,
            policy=policy, evaluation_date=lease["evaluation_date"],
        )
        refs = company_judgments.build_company_scopes(
            scoring_input=scoring_input,
            round_id=ids["scored_run_id"],
            network_name=grading["network_name"],
            netuid=RESEARCH_NETUID,
            scorer_image_digest=str(configuration.get("scorer_image_digest") or ""),
            scorer_image_reference=str(configuration.get("scorer_image_reference") or ""),
            integrity_policy=str(configuration.get("integrity_policy") or ""),
            company_quality_policy=str(configuration.get("company_quality_policy") or ""),
            company_judgment_policy=str(configuration.get("company_judgment_policy") or ""),
        )
        # A fresh grade reuses no historical judgment: every company is a miss.
        lease["company_judgment_cache"] = company_judgments.validate_lease_context({
            "schema_version": company_judgments.LEASE_SCHEMA_VERSION,
            "hits": [],
            "misses": [
                {key: ref[key] for key in ("company_index", "cache_key", "company_input_hash")}
                | {"authority_slot": 0}
                for ref in refs
            ],
        })
    return lease


# -- validation and classes -----------------------------------------------------


def validate_grade_output(lease, case, companies, document):
    """Check a scorer output exactly as handle_complete checks an accepted score."""
    from lab_arena import company_judgments, contact_policy, quality_policy, scoring

    grading, configuration = _frozen(case)
    if lease.get("scored_output") != {"companies": json.loads(encode(companies))}:
        raise GradeUnavailable("grade_lease_unbound")
    try:
        output = scoring.validate_scoring_output_document(document)
    except scoring.ScoringError:
        raise GradeUnavailable("grade_output_invalid") from None
    if output["scored_run_id"] != lease["scored_run_id"]:
        raise GradeUnavailable("grade_output_unbound")
    if "failure" in output:
        raise GradeUnavailable("grade_" + output["failure"])
    policy = contracts.validate_scorer_policy(lease["scorer_policy"])
    icp = grading["evaluation_icp"]
    quality = quality_policy.enabled(configuration)
    try:
        scoring.validate_breakdowns_for_item(
            output["breakdowns"], icp=icp, companies=companies,
            max_scored_companies=int(policy["max_scored_companies"]),
            integrity_policy=contact_policy.integrity_adapter(policy["scoring_adapter_version"]),
            contacts_required=contact_policy.enabled(configuration),
            company_quality=quality,
        )
        if lease.get("company_judgment_cache") is not None:
            context = company_judgments.validate_lease_context(lease["company_judgment_cache"])
            new = company_judgments.validate_new_company_judgments(
                output.get("company_judgments") or [], lease_context=context,
                require_complete=quality,
            )
            new_by_key = {item["cache_key"]: item["raw_judgment"] for item in new}
            rows = sorted(context["misses"], key=lambda item: item["company_index"])
            expected = scoring.project_company_judgments(
                companies[:len(rows)],
                [new_by_key.get(item["cache_key"]) for item in rows],
                contacts_required=contact_policy.enabled(configuration),
                company_quality=quality,
                company_input_contract=scoring.company_input_contract.from_scorer_policy(policy),
                scored_indexes=scoring.verify.bucket_skip(
                    icp, companies, max_scored_companies=int(policy["max_scored_companies"]),
                )[0],
                consumed_indexes=set(),
            )
            if output["breakdowns"] != expected:
                raise GradeUnavailable("grade_breakdowns_tampered")
        elif output.get("company_judgments"):
            raise GradeUnavailable("grade_output_unbound")
    except (scoring.ScoringError, company_judgments.CompanyJudgmentError, contracts.ArenaContractError):
        raise GradeUnavailable("grade_breakdowns_invalid") from None
    return output


def _scored_judgments(case, companies, output):
    """The scored slice and each scored company's breakdown, by company index."""
    from lab_arena import verify

    grading, configuration = _frozen(case)
    breakdowns = output["breakdowns"]
    scored = verify.scored_row(
        "research", 0, output["scored_run_id"], grading["evaluation_icp"], companies, breakdowns,
        configuration["scorer_policy"],
    )
    return scored, dict(zip(scored["scored_company_indexes"], breakdowns))


def company_classes(case, companies, output):
    """Each delivered company's native class, derived as the training exporter does."""
    from lab_arena import training_dataset, verify

    grading, configuration = _frozen(case)
    icp = grading["evaluation_icp"]
    scored, indexed = _scored_judgments(case, companies, output)
    skipped = set(scored["skipped_company_indexes"])
    rows = [
        {
            "company_index": index,
            "company": company,
            "label_status": "scored" if index in indexed else "skipped" if index in skipped else "outside_evaluated_slice",
            "judgment": indexed.get(index),
        }
        for index, company in enumerate(companies)
    ]
    records = training_dataset.records_from_example({
        "configuration": configuration,
        "icp": icp,
        "evaluation_date": case["evaluation_date"],
        "score_run_id": output["scored_run_id"],
        "companies": rows,
    })
    allowed = set(verify.employee_count_buckets_for_icp(icp))
    result = []
    for record in records:
        index = record["meta"]["company_index"]
        company = companies[index]
        label = record["label"]
        label_class, sub_reason = label["class"], label.get("sub_reason")
        if label_class == "bucket_skipped":
            # The scorer skips a company whose submitted size band is unknown
            # or outside the ICP. Only a known band outside the ICP is a
            # determination; an unknown band was never judged.
            bucket = verify.company_employee_bucket(company)
            if bucket and bucket not in allowed:
                label_class, sub_reason = SIZE_OUTSIDE_ICP, bucket
            else:
                sub_reason = "employee_size_unknown"
        # The retained-evidence gate the frozen labels passed. A positive label
        # must keep its proof (primary-signal page excerpt, identity
        # observation, quoted fit dimensions), so it gates coverage for
        # qualified only. A negative verdict stands on its judge binding; an
        # "insufficient evidence" verdict lacks quoted proof by definition, and
        # a structured provider fact is real evidence. Its gap is still
        # recorded for export. Deterministic rejections have no evidence.
        gap = None if label_class in DETERMINISTIC_CLASSES else training_dataset._evidence_gap(record)
        result.append({
            "company_index": index,
            "company": company.get("company_name"),
            "class": label_class,
            "sub_reason": sub_reason,
            "covered": label_class in COVERED_CLASSES and (label_class != QUALIFIED or gap is None),
            "source_evidence": record["input"]["source_evidence"],
            **({"evidence_gap": gap} if gap else {}),
            **({"source_evidence_error": record["source_evidence_error"]}
               if record.get("source_evidence_error") else {}),
        })
    return result


def _request_text(value):
    """All text in a provider request, casefolded, as the judge model received it."""
    if isinstance(value, str):
        return [value.casefold()]
    if isinstance(value, dict):
        return [text for item in value.values() for text in _request_text(item)]
    if isinstance(value, list):
        return [text for item in value for text in _request_text(item)]
    return []


def _relayed_judge_requests(transcript_events, ledger_document, judge_models):
    """Judge-model requests this gateway relayed that returned a 2xx response.

    The call must be in this grade's ledger as settled, or uncertain while
    OpenRouter's delayed generation cost is pending, never refused or released.
    """
    answered = {c["call_identity"] for c in ledger_document.get("calls", ())
                if c.get("state") in ("settled", "uncertain") and c.get("provider") == "openrouter"}
    found, pending = [], None
    for event in transcript_events:
        if event["kind"] == "grade_provider_request":
            pending = event["data"]
            continue
        request, pending = pending, None
        if event["kind"] != "grade_provider_result" or not isinstance(request, dict):
            continue
        document = event["data"] if isinstance(event["data"], dict) else {}
        call = document.get("call") if isinstance(document.get("call"), dict) else {}
        parameters = request.get("parameters") if isinstance(request.get("parameters"), dict) else {}
        status = document.get("status")
        if (str(request.get("operation_id", "")).startswith("openrouter.")
                and parameters.get("model") in judge_models
                and type(status) is int and 200 <= status < 300
                and isinstance(document.get("body_b64"), str) and document["body_b64"]
                and call.get("call_identity") in answered):
            found.append(("\n".join(_request_text(parameters)), call["call_identity"]))
    return found


def _company_markers(company):
    """The company's submitted name, the scorer's normalized name and its website host."""
    from urllib.parse import urlsplit

    markers = {str(company.get("company_name") or "").strip().casefold()}
    try:
        host = (urlsplit(str(company.get("company_website") or "")).hostname or "").casefold()
    except ValueError:
        host = ""
    markers.add(host.removeprefix("www."))
    from qualification.scoring.arena_integrity import canonical_company_identity

    identity = canonical_company_identity(company)
    markers |= {identity.normalized_name.casefold(), identity.website_host.casefold(),
                identity.registrable_domain.casefold()}
    return {m for m in markers if len(m) >= 3}


def _final_attempt_events(transcript_events):
    """Transcript events after the last grade_start: the attempt whose output was graded."""
    starts = [n for n, event in enumerate(transcript_events) if event["kind"] == "grade_start"]
    return transcript_events[starts[-1] + 1:] if starts else list(transcript_events)


def _alias_keys(company):
    from qualification.scoring.arena_integrity import canonical_company_identity, company_identity_alias_keys

    return set(company_identity_alias_keys(canonical_company_identity(company)))


def _duplicate_reproduced(index, companies, judgments, bound):
    """The scorer's pre-provider duplicate rule, recomputed from the submitted companies.

    The scorer flags a company as a duplicate when its submitted identity alias
    matches an earlier company that reserved it: one whose fit gate matched,
    whose paragraph gate passed and that was not itself a duplicate. The
    earlier company must also be backed by its own relayed judge call here.
    """
    from qualification.scoring.arena_integrity import company_fit_verified
    from qualification.scoring.competition import _intent_details_gate_passed

    aliases = _alias_keys(companies[index])
    for prior in bound:
        judgment = judgments.get(prior["company_index"])
        if (prior["company_index"] < index and prior["judge_calls"] and isinstance(judgment, dict)
                and company_fit_verified(judgment) and _intent_details_gate_passed(judgment)
                and judgment.get("duplicate_company") is not True
                and aliases & _alias_keys(companies[prior["company_index"]])):
            return True
    return False


def _claim_rejection_reproduced(company, judgment):
    """The scorer's pre-provider claim-contract codes, recomputed from the submitted company."""
    from lab_arena.training_dataset import _CLAIM_CODES
    from qualification.company_quality import normalize_company_claim

    reason = str((judgment or {}).get("failure_reason") or "")
    claimed = {code for code in _CLAIM_CODES if code in reason}
    return bool(claimed) and claimed <= set(normalize_company_claim(company)[1])


def _deterministic_reproduced(item, companies, judgments, bound):
    index, label_class = item["company_index"], item["class"]
    if label_class == SIZE_OUTSIDE_ICP:
        return True  # company_classes derives it from the submitted band and the ICP.
    if label_class == "duplicate":
        return _duplicate_reproduced(index, companies, judgments, bound)
    if label_class == "invalid_submission":
        return _claim_rejection_reproduced(companies[index], judgments.get(index))
    return False


def bind_judge_calls(case, companies, classes, transcript_events, ledger_document, judgments=None):
    """Count a verdict only when a relayed judge call named the company, or the gateway reproduces it.

    A company counts as covered only when at least one judge-model request
    that this gateway relayed and answered (2xx, settled or uncertain in this
    grade's own ledger) during the final attempt names it by submitted name,
    normalized name or website host. Earlier attempts' calls never back the
    final attempt's verdicts.

    Three deterministic rejections need no judge call when the gateway
    reproduces them from the submitted companies: a size band outside the ICP,
    a pre-provider duplicate of an earlier judged company with the same
    submitted identity alias, and a claim-contract code that
    normalize_company_claim also returns. Any other duplicate or invalid
    submission (a post-judgment duplicate, a model-contract rejection) is held
    to the judge binding.

    This stops bare or lazy grades that never judged the companies. It cannot
    prove which call produced which verdict: breakdowns do not name their
    calls, so a worker could name every company in one cheap call and
    fabricate verdicts. The residual trust is in the Primary host that runs
    the pinned worker and the frozen scorer image, the same trust Arena places
    in a score run's validator.
    """
    _, configuration = _frozen(case)
    judge_models = set((configuration["scorer_policy"].get("judge_models") or {}).values())
    requests = _relayed_judge_requests(_final_attempt_events(transcript_events), ledger_document, judge_models)
    judgments = judgments or {}
    bound = []
    for item in classes:
        markers = _company_markers(companies[item["company_index"]])
        calls = sorted({identity for text, identity in requests
                        if any(marker in text for marker in markers)})
        backed = bool(calls) or (item["class"] in DETERMINISTIC_CLASSES
                                 and _deterministic_reproduced(item, companies, judgments, bound))
        bound.append(dict(
            item, judge_calls=calls,
            covered=item["covered"] and backed,
            **({} if backed else {"judge_binding": "no_relayed_judge_call"}),
        ))
    return bound


def checked_from_classes(case, companies, classes, *, notes=""):
    """The judge-packet grade for a fresh native classification."""
    evidence = encode([c["source_evidence"] for c in classes]).decode()
    uncovered = not all(c["covered"] for c in classes) or len(classes) != len(companies)
    if len(evidence) > 65536:
        # A clipped quote is never proof. Preserve the row for review.
        evidence = "Retained native evidence exceeds the judge packet limit."
        uncovered = True
    return {
        "icp_sha256": contracts.document_hash(case["icp"]),
        "output_sha256": contracts.document_hash(companies),
        "facts": evidence,
        "reference_answer": encode(
            [{k: c[k] for k in ("company", "class", "sub_reason")} for c in classes]
        ).decode(),
        "grading_notes": notes or "Fresh native company grade by the frozen Arena scorer for this case.",
        "checks": {
            "nonempty_output": bool(companies),
            "native_coverage": not uncovered,
            "distinct_companies": len(
                {str(c.get("company_website", "")).lower() for c in companies}
            ) == len(companies),
            "native_qualified": bool(classes) and all(c["class"] == QUALIFIED for c in classes),
        },
    }


def unverified(case, companies, code):
    """A grade that did not complete finishes the job as unverified research."""
    # No class for a delivered company leaves native_coverage false.
    return checked_from_classes(case, companies, [], notes=f"Fresh native grade unavailable: {code}.")


# -- platform-funded grader broker ---------------------------------------------


def parse_secret_environment(raw):
    """Read only the three platform keys from a gateway env secret (JSON or KEY=VALUE)."""
    wanted = set(PLATFORM_KEY_ENV.values())
    try:
        parsed = json.loads(raw)
    except ValueError:
        parsed = None
    values = {}
    if isinstance(parsed, dict):
        values = {k: str(v) for k, v in parsed.items() if k in wanted and isinstance(v, str)}
    else:
        for line in str(raw).replace("\x00", "\n").splitlines():
            line = line.strip()
            if line.startswith("export "):
                line = line[7:].strip()
            key, sep, value = line.partition("=")
            if not sep or key.strip() not in wanted:
                continue
            try:
                parts = shlex.split(value, posix=True)
            except ValueError:
                parts = [value]
            values[key.strip()] = parts[0] if len(parts) == 1 else value.strip()
    return values


def platform_keys(environ=None, secrets_client=None):
    """Exactly the three platform provider keys: process environment, else the gateway secret."""
    environ = os.environ if environ is None else environ
    found = {name: environ.get(name, "").strip() for name in PLATFORM_KEY_ENV.values()}
    if not all(found.values()):
        try:
            if secrets_client is None:
                import boto3

                secrets_client = boto3.client(
                    "secretsmanager",
                    region_name=environ.get("AWS_REGION") or environ.get("AWS_DEFAULT_REGION") or None,
                )
            raw = secrets_client.get_secret_value(
                SecretId=environ.get(SECRET_ID_ENV) or DEFAULT_SECRET_ID
            )["SecretString"]
        except Exception:
            raise GradeUnavailable("platform_keys_unavailable") from None
        stored = parse_secret_environment(raw)
        found = {name: found[name] or stored.get(name, "").strip() for name in found}
    if not all(found.values()):
        raise GradeUnavailable("platform_keys_unavailable")
    return {provider: found[name] for provider, name in PLATFORM_KEY_ENV.items()}


def grade_budget(environ=None):
    environ = os.environ if environ is None else environ
    raw = environ.get(BUDGET_ENV, "").strip()
    if not raw:
        return DEFAULT_BUDGET_MICROUSD
    value = int(raw)
    if not 1 <= value <= 100_000_000:
        raise GradeUnavailable("grade_budget_invalid")
    return value


def _now():
    return datetime.now(timezone.utc).isoformat()


def scoring_call_quotas(configuration):
    """The per-provider call quotas a score run of the frozen round receives.

    As in Arena, a Deepline quota of 0 with a frozen catalog and a per-ICP
    cost policy means budget-only Deepline: no call-count limit, bounded only
    by the dollar cap. It is returned as None.
    """
    quotas = configuration.get("scoring_call_quotas")
    if not isinstance(quotas, dict) or not all(
            type(quotas.get(p)) is int and quotas[p] >= 0 for p in QUOTA_PROVIDERS):
        raise GradeUnavailable("grade_quota_missing")
    limits = {p: quotas[p] for p in QUOTA_PROVIDERS}
    if limits["deepline"] == 0:
        if (configuration.get("deepline_catalog") is None
                or configuration.get("sourcing_cost_eligibility_policy")
                not in contracts.PER_ICP_SUCCESSFUL_CALLS_COST_POLICIES):
            raise GradeUnavailable("grade_quota_missing")
        limits["deepline"] = None
    return limits


def grade_cap(configuration, ceiling_microusd):
    """Runaway-spend cap: the platform ceiling, never above the round's scoring cap."""
    cap = configuration.get("scoring_cap_microusd")
    if cap is None:
        return int(ceiling_microusd)
    if type(cap) is not int or cap < 1:
        raise GradeUnavailable("grade_cap_invalid")
    return min(int(ceiling_microusd), cap)


class GraderLedger:
    """Bounded in-memory CallStore for one research grade, funded by the platform.

    Admission mirrors an Arena score run: each provider's call count (reserved,
    dispatched, settled or uncertain) is limited by the frozen round's
    ``scoring_call_quotas``. A platform dollar cap on settled plus in-flight
    reservations guards only against runaway spend. Any refusal fails the
    grade closed. Every reservation, dispatch and settlement is recorded with
    amounts; an uncertain call keeps its full reservation as committed spend.
    """

    def __init__(self, *, run_id, lease_token_hash, budget_microusd, quotas):
        self.run_id, self.lease_token_hash = run_id, lease_token_hash
        # Every attempt's run id; all attempts share this ledger and its limits.
        self.run_ids = [run_id]
        self.budget_microusd = int(budget_microusd)
        self.quotas = dict(quotas)
        self.lock = threading.Lock()
        self.calls = {}
        self.entries = []
        self.budget_exhausted = False
        self.quota_exhausted = False

    def _used(self, provider):
        return sum(1 for c in self.calls.values() if c["provider"] == provider
                   and c["state"] in ("reserved", "dispatched", "settled", "uncertain"))

    def _stale(self, run_id, lease_token_hash):
        return run_id not in self.run_ids or lease_token_hash != self.lease_token_hash

    def add_attempt(self, run_id):
        with self.lock:
            if run_id not in self.run_ids:
                self.run_ids.append(run_id)

    def _committed(self):
        return sum(
            call["actual"] if call["state"] == "settled" else call["amount"]
            for call in self.calls.values()
            if call["state"] in ("reserved", "dispatched", "settled", "uncertain")
        )

    def _entry(self, kind, call, amount, **extra):
        self.entries.append({
            "entry_id": len(self.entries) + 1,
            "entry_kind": kind,
            "run_id": call.get("run_id", self.run_id),
            "call_identity": call["identity"],
            "operation_id": call["operation_id"],
            "provider": call["provider"],
            "funding_source": "host",
            "amount_microusd": amount,
            "recorded_at": _now(),
            **extra,
        })

    def _view(self, call):
        return {
            "status": call["state"],
            "idempotent": True,
            "call_identity": call["identity"],
            "amount_microusd": call["actual"] if call["state"] == "settled" else call["amount"],
            "terminal_response": call.get("terminal"),
            "reason": call.get("reason"),
            "account_failure_evidence": (call.get("uncertain_doc") or {}).get("account_failure_evidence"),
        }

    def reserve_call(self, *, run_id, lease_token_hash, call_identity, operation_id, provider,
                     funding_source, amount_microusd, call_doc, lease_ttl_seconds=None):
        with self.lock:
            if self._stale(run_id, lease_token_hash):
                return {"status": "stale"}
            existing = self.calls.get(call_identity)
            if existing is not None:
                return self._view(existing)
            call = {"identity": call_identity, "operation_id": operation_id, "provider": provider,
                    "amount": 0, "actual": 0, "call_doc": dict(call_doc), "run_id": run_id}
            amount = int(amount_microusd)
            if call_doc.get("reserve_remaining_budget") is True:
                amount = max(0, self.budget_microusd - self._committed())
            reason = None
            if funding_source != "host":
                reason = "funding_source_not_platform"
            elif self.quotas.get(provider, 0) is not None and self._used(provider) >= self.quotas.get(provider, 0):
                reason = "per_icp_quota"
                self.quota_exhausted = True
            elif (amount <= 0 and call_doc.get("reserve_remaining_budget") is True) or (
                    self._committed() + amount > self.budget_microusd):
                reason = "provider_cost_cap"
                self.budget_exhausted = True
            if reason:
                call.update(state="refused", reason=reason)
                self.calls[call_identity] = call
                self._entry("refusal", call, 0, reason=reason, requested_microusd=amount)
                return {"status": "refused", "idempotent": False, "reason": reason, "call_identity": call_identity}
            call.update(state="reserved", amount=amount)
            self.calls[call_identity] = call
            self._entry("reservation", call, amount)
            return {"status": "reserved", "idempotent": False, "call_identity": call_identity,
                    "amount_microusd": amount}

    # A fresh grade never replays a cached judgment: same admission as any call.
    reserve_judgment_call = reserve_call

    def release_undispatched_call(self, *, run_id, lease_token_hash, call_identity, call_doc, reason,
                                  dispatch_entry_id=None):
        with self.lock:
            if self._stale(run_id, lease_token_hash):
                return {"status": "stale"}
            call = self.calls.get(call_identity)
            if call is None or call["state"] not in ("reserved", "dispatched"):
                return self._view(call) if call else {"status": "not_reserved"}
            call.update(state="recovered", amount=0, reason=reason)
            self._entry("recovery", call, 0, reason=reason)
            return {"status": "recovered", "idempotent": False, "call_identity": call_identity}

    def mark_dispatched(self, *, run_id, lease_token_hash, call_identity):
        with self.lock:
            if self._stale(run_id, lease_token_hash):
                return {"status": "stale"}
            call = self.calls.get(call_identity)
            if call is None:
                return {"status": "not_reserved"}
            if call["state"] != "reserved":
                return self._view(call)
            call["state"] = "dispatched"
            self._entry("dispatch", call, call["amount"])
            return {"status": "dispatched", "idempotent": False, "call_identity": call_identity,
                    "amount_microusd": call["amount"], "dispatch_entry_id": len(self.entries)}

    def settle_call(self, *, run_id, lease_token_hash, call_identity, actual_microusd, terminal_response,
                    lease_ttl_seconds=None):
        with self.lock:
            if self._stale(run_id, lease_token_hash):
                return {"status": "stale"}
            call = self.calls[call_identity]
            if call["state"] != "dispatched":
                return self._view(call)
            call.update(state="settled", actual=int(actual_microusd), terminal=terminal_response)
            self._entry("settlement", call, int(actual_microusd), reserved_microusd=call["amount"])
            return {"status": "settled", "idempotent": False, "actual_microusd": int(actual_microusd),
                    "released_microusd": max(0, call["amount"] - int(actual_microusd)),
                    "terminal_response": terminal_response}

    def mark_uncertain(self, *, run_id, lease_token_hash, call_identity, call_doc, lease_ttl_seconds=None):
        with self.lock:
            if self._stale(run_id, lease_token_hash):
                return {"status": "stale"}
            call = self.calls[call_identity]
            if call["state"] != "dispatched":
                return self._view(call)
            call.update(state="uncertain", uncertain_doc=dict(call_doc))
            self._entry("uncertain", call, call["amount"])
            return {"status": "uncertain", "idempotent": False, "amount_microusd": call["amount"]}

    def recover_deepline_response(self, *, run_id, lease_token_hash, call_identity, request_hash,
                                  execution_key, credential_fingerprint, request_id, operation,
                                  actual_microusd, terminal_response, lease_ttl_seconds=None):
        """Retain a completed Deepline response, as lab_arena_recover_deepline_response_v1 does."""
        with self.lock:
            if self._stale(run_id, lease_token_hash):
                return {"status": "stale"}
            call = self.calls.get(call_identity)
            if (call is None or call["provider"] != "deepline"
                    or call["state"] not in ("dispatched", "uncertain", "settled")
                    or call.get("request_id", request_id) != request_id
                    or (call["state"] == "dispatched" and actual_microusd is None)
                    or (call["state"] == "settled" and actual_microusd is not None
                        and call["actual"] != int(actual_microusd))):
                return {"status": "conflict"}
            call["request_id"] = request_id
            if call["state"] in ("dispatched", "uncertain") and actual_microusd is not None:
                actual = int(actual_microusd)
                call.update(state="settled", actual=actual, terminal=terminal_response)
                self._entry("settlement", call, actual, reserved_microusd=call["amount"],
                            deepline_response_recovery=True)
                return {"status": "settled", "idempotent": False, "call_identity": call_identity,
                        "actual_microusd": actual, "amount_microusd": actual,
                        "released_microusd": max(0, call["amount"] - actual),
                        "terminal_response": terminal_response}
            return self._view(call)

    def run_quota_snapshot(self, run_id, lease_token_hash):
        """Arena's quota snapshot shape for this grade's counters."""
        if self._stale(run_id, lease_token_hash):
            return {"status": "stale"}
        with self.lock:
            providers = {}
            for provider in QUOTA_PROVIDERS:
                used = self._used(provider)
                limit = self.quotas.get(provider, 0)
                # Budget-only Deepline reports Arena's 0 limit with no count bound.
                providers[provider] = {
                    "limit": limit or 0, "used": used,
                    "remaining": None if limit is None else max(0, limit - used),
                    "inflight": sum(1 for c in self.calls.values() if c["provider"] == provider
                                    and c["state"] in ("reserved", "dispatched")),
                }
        return {"schema_version": "leadpoet.lab_arena.quota_snapshot.v1", "providers": providers}

    def get_run(self, run_id):
        return None

    def list_ledger(self, *, call_identity=None, limit=None, **_kwargs):
        with self.lock:
            rows = [
                {k: v for k, v in entry.items() if k != "recorded_at"}
                | {"entry_doc": self.calls[entry["call_identity"]]["call_doc"]}
                for entry in self.entries
                if call_identity is None or entry["call_identity"] == call_identity
            ]
        return rows[:limit] if limit else rows

    def document(self):
        with self.lock:
            settled = sum(c["actual"] for c in self.calls.values() if c["state"] == "settled")
            uncertain = sum(c["amount"] for c in self.calls.values() if c["state"] in ("reserved", "dispatched", "uncertain"))
            return {
                "schema": "collection.research-grade-ledger.v1",
                "funding_source": "host",
                "run_id": self.run_id,
                "attempt_run_ids": list(self.run_ids),
                "budget_microusd": self.budget_microusd,
                "scoring_call_quotas": dict(self.quotas),
                "quota_exhausted": self.quota_exhausted,
                "settled_microusd": settled,
                "uncertain_microusd": uncertain,
                "committed_microusd": settled + uncertain,
                "budget_exhausted": self.budget_exhausted,
                "calls": [
                    {"call_identity": c["identity"], "operation_id": c["operation_id"],
                     "provider": c["provider"], "state": c["state"],
                     "reserved_microusd": c["amount"], "actual_microusd": c["actual"],
                     **({"reason": c["reason"]} if c.get("reason") else {})}
                    for c in self.calls.values()
                ],
                "entries": list(self.entries),
            }


def grade_run_context(lease, configuration, lease_token_hash):
    """The broker identity service._run_context gives a score run, for this grade."""
    from lab_arena import broker as broker_module

    policy = configuration.get("scorer_policy") or {}
    return broker_module.RunContext(
        run_id=lease["run_id"], assignment_id=lease["assignment_id"], attempt=int(lease.get("attempt", 1)), icp_position=0,
        lease_token_hash=lease_token_hash, miner_hotkey="", submission_id=lease["scored_run_id"],
        stage=1, kind="score", round_id=lease["scored_run_id"],
        judgment_cache_scope={
            "round_id": lease["scored_run_id"],
            "evaluation_date": lease["evaluation_date"],
            "scorer_image_digest": configuration.get("scorer_image_digest"),
            "scorer_image_reference": configuration.get("scorer_image_reference"),
            "scorer_policy": policy,
        },
        deepline_catalog=configuration.get("deepline_catalog"),
        judge_reasoning_capture_policy=policy.get("env_bindings", {}).get("ARENA_JUDGE_REASONING_CAPTURE_POLICY"),
        judge_reasoning_route_registry=configuration.get(
            "judge_reasoning_route_registry", configuration.get("reasoning_route_registry")),
        judge_provider_routing=configuration.get("judge_provider_routing"),
    )


class PlatformGradeBroker:
    """Execute scorer provider frames with the Arena broker on platform keys."""

    def __init__(self, lease, configuration, *, keys, price_table, transport, budget_microusd):
        from lab_arena import broker as broker_module

        token_hash = "sha256:" + hashlib.sha256(secrets.token_bytes(32)).hexdigest()
        self.ledger = GraderLedger(run_id=lease["run_id"], lease_token_hash=token_hash,
                                   budget_microusd=grade_cap(configuration, budget_microusd),
                                   quotas=scoring_call_quotas(configuration))
        self.transport = transport
        self.context = grade_run_context(lease, configuration, token_hash)
        self.configuration, self.token_hash = configuration, token_hash

        def key_for(provider):
            if not keys.get(provider):
                raise broker_module.BrokerError("broker_unavailable")
            return keys[provider]

        self.broker = broker_module.Broker(
            store=self.ledger, key_for=key_for,
            judge_models=dict(configuration["scorer_policy"].get("judge_models") or {}),
            price_table=price_table, transport=transport,
            lease_ttl_seconds=int(configuration["lease_ttl_seconds"]),
        )

    def __call__(self, frame):
        if not isinstance(frame, dict) or set(frame) != {"operation_id", "parameters", "timeout_ms", "action_sequence"}:
            raise GradeUnavailable("grade_frame_invalid")
        from lab_arena import broker as broker_module, reasoning_capture

        # Same frame bounds as the gateway's handle_provider for a score run.
        responses = frame["operation_id"] == "openrouter.responses"
        limits = (contracts.RESPONSES_PROVIDER_FRAME_LIMITS if responses
                  else contracts.PROVIDER_FRAME_LIMITS)
        if broker_module._reasoning_contract(self.context)[0] == reasoning_capture.POLICY:
            limits = (contracts.FULL_THINKING_RESPONSES_PROVIDER_FRAME_LIMITS if responses
                      else contracts.FULL_THINKING_PROVIDER_FRAME_LIMITS)
        try:
            contracts.check_strict_document(frame, limits)
        except contracts.ArenaContractError:
            raise GradeUnavailable("grade_frame_invalid") from None
        if type(frame["timeout_ms"]) is not int or type(frame["action_sequence"]) is not int:
            raise GradeUnavailable("grade_frame_invalid")
        result = self.broker.execute(
            self.context, operation_id=str(frame["operation_id"]), parameters=frame["parameters"],
            action_sequence=frame["action_sequence"], timeout_ms=frame["timeout_ms"],
        )
        return result.to_document()

    def start_attempt(self, lease):
        """Serve a retry under its own run id, on the same ledger and limits."""
        self.ledger.add_attempt(lease["run_id"])
        self.context = grade_run_context(lease, self.configuration, self.token_hash)

    def close(self):
        """Close the per-grade provider transport, if it holds connections."""
        close = getattr(self.transport, "close", None)
        if callable(close):
            close()


def platform_broker_factory(environ=None, secrets_client=None, transport=None, price_table=None):
    """Production grader broker: platform keys, live OpenRouter prices, bounded ledger."""

    def build(lease, configuration):
        from lab_arena import broker as broker_module

        keys = platform_keys(environ, secrets_client)
        try:
            prices = price_table or broker_module.fetch_openrouter_price_table()
        except Exception:
            raise GradeUnavailable("grade_prices_unavailable") from None
        return PlatformGradeBroker(
            lease, configuration, keys=keys, price_table=prices,
            transport=transport or broker_module.HttpxProviderTransport(),
            budget_microusd=grade_budget(environ),
        )

    return build


# -- relay ----------------------------------------------------------------------


class Transcript:
    """Lossless bounded record of the grade's relayed traffic."""

    def __init__(self):
        self.events, self.bytes = [], 0

    def append(self, kind, data):
        size = len(encode(data))
        if self.bytes + size > MAX_GRADE_TRACE_BYTES:
            raise GradeUnavailable("grade_trace_limit")
        self.bytes += size
        self.events.append({"kind": kind, "recorded_at": _now(), "data": data})

    def document(self):
        return {"schema": "collection.research-grade-transcript.v1", "events": self.events}


def _receive_by(reader, remaining):
    """One frame, or GradeUnavailable("grade_timeout") when the worker is silent.

    A hung worker never holds the gateway past the grade deadline; the caller
    then abandons the channel, which ends the blocked read.
    """
    box = []

    def read():
        try:
            box.append(("ok", receive(reader)))
        except Exception as exc:  # Reported to the caller below.
            box.append(("error", exc))

    thread = threading.Thread(target=read, name="research-grade-read", daemon=True)
    thread.start()
    thread.join(max(0.0, remaining))
    if not box:
        raise GradeUnavailable("grade_timeout")
    status, value = box[0]
    if status == "error":
        raise GradeUnavailable("grade_protocol")
    return value


def relay_grade(reader, writer, lease, provider, transcript, *, seconds=GRADE_SECONDS,
                clock=time.monotonic):
    """Ask the Primary worker to grade, serving its provider frames, until a result."""
    if seconds <= 0:
        raise GradeUnavailable("grade_timeout")
    transcript.append("grade_start", {"run_id": lease.get("run_id"), "attempt": lease.get("attempt", 1)})
    send(writer, {"type": "grade_start", "lease": lease})
    deadline = clock() + seconds
    for _ in range(MAX_GRADE_EVENTS):
        event = _receive_by(reader, deadline - clock())
        if clock() > deadline:
            raise GradeUnavailable("grade_timeout")
        if set(event) == {"type", "frame"} and event["type"] == "grade_provider":
            transcript.append("grade_provider_request", event["frame"])
            document = provider(event["frame"])
            transcript.append("grade_provider_result", document)
            send(writer, {"type": "grade_provider_result", "document": document})
        elif set(event) == {"type", "document"} and event["type"] == "grade_result":
            transcript.append("grade_result", event["document"])
            return event["document"]
        elif set(event) == {"type", "code"} and event["type"] == "grade_error":
            transcript.append("grade_error", {"code": event["code"]})
            code = event["code"] if isinstance(event["code"], str) and len(event["code"]) <= 64 else "invalid"
            raise GradeUnavailable("worker_" + code)
        else:
            raise GradeUnavailable("grade_protocol")
    raise GradeUnavailable("grade_event_limit")


def attempt_lease(lease, attempt):
    """Arena's retry identity: a distinct run id (and sandbox) per attempt."""
    if attempt == 1:
        return lease
    return dict(lease, run_id=f"{lease['run_id']}:{attempt}", attempt=attempt)


def _relay_attempts(reader, writer, lease, broker, transcript, record, clock):
    """Relay up to three attempts on one channel, retrying only judge failures."""
    deadline = clock() + GRADE_SECONDS
    attempts = record.setdefault("attempts", [])
    for attempt in range(1, MAX_GRADE_ATTEMPTS + 1):
        current = attempt_lease(lease, attempt)
        if attempt > 1:
            broker.start_attempt(current)
        try:
            document = relay_grade(reader, writer, current, broker, transcript,
                                   seconds=deadline - clock(), clock=clock)
        except GradeUnavailable as exc:
            attempts.append({"attempt": attempt, "run_id": current["run_id"], "outcome": exc.code})
            if (exc.code not in RETRYABLE_WORKER_CODES or attempt == MAX_GRADE_ATTEMPTS
                    or broker.ledger.budget_exhausted or broker.ledger.quota_exhausted):
                raise
            continue
        failure = _retryable_scorer_failure(document)
        if (failure and attempt < MAX_GRADE_ATTEMPTS and deadline > clock()
                and not broker.ledger.budget_exhausted and not broker.ledger.quota_exhausted):
            # The scorer's own terminal judge failure, as Arena's runner reports it.
            attempts.append({"attempt": attempt, "run_id": current["run_id"], "outcome": "scorer_" + failure})
            continue
        attempts.append({"attempt": attempt, "run_id": current["run_id"],
                         "outcome": "scorer_" + failure if failure else "grade_result"})
        # On the last attempt a scorer failure is returned and fails validation closed.
        return document
    raise GradeUnavailable("grade_attempts_exhausted")  # Unreachable: the last attempt returns or raises.


def _retryable_scorer_failure(document):
    """judge_error or judge_timeout from a valid scorer failure document, else None."""
    from lab_arena import scoring

    try:
        output = scoring.validate_scoring_output_document(document)
    except scoring.ScoringError:
        return None
    failure = output.get("failure")
    return failure if failure in ("judge_error", "judge_timeout") else None


def run_grade(case, companies, channel, *, job_id, broker_factory, save=None, clock=time.monotonic):
    """Grade delivered companies with the frozen scorer; never raises for a failed grade.

    Returns (checked, record). ``record`` holds the lease, output, classes,
    ledger and transcript (or the failure code) for persistence.
    """
    record = {"grader": GRADER}
    transcript = Transcript()
    broker = None
    try:
        lease = build_grade_lease(case, companies, job_id=job_id)
        record["lease"] = lease
        if save is not None:
            save("research-grade-lease", lease)
        broker = broker_factory(lease, case["grading"]["configuration"])
        reader, writer = channel
        document = _relay_attempts(reader, writer, lease, broker, transcript, record, clock)
        if broker.ledger.budget_exhausted:
            raise GradeUnavailable("grade_budget_exhausted")
        if broker.ledger.quota_exhausted:
            raise GradeUnavailable("grade_quota_exhausted")
        record["output"] = document
        output = validate_grade_output(lease, case, companies, document)
        classes = bind_judge_calls(case, companies, company_classes(case, companies, output),
                                   transcript.events, broker.ledger.document(),
                                   judgments=_scored_judgments(case, companies, output)[1])
        record["classes"] = classes
        checked = checked_from_classes(case, companies, classes)
    except GradeUnavailable as exc:
        record["error"] = exc.code
        checked = unverified(case, companies, exc.code)
    except Exception as exc:
        record["error"] = "grade_failed:" + type(exc).__name__
        checked = unverified(case, companies, record["error"])
    record["transcript"] = transcript.document()
    if broker is not None:
        record["ledger"] = broker.ledger.document()
        close = getattr(broker, "close", None)
        if callable(close):
            try:
                close()
            except Exception:
                pass  # The grade result never depends on closing a transport.
    return checked, record


def exportable_grade(artifacts):
    """The research-pack copy of a grade's artifacts, under the training privacy filter.

    The private store keeps the full artifacts. The export keeps only hashes of
    the relay transcript, and drops scorer output and class evidence text when
    the filter redacted anything, as the judge packet does.
    """
    from lab_arena import training_capture

    exported, redacted = {}, False
    for name, value in sorted(artifacts.items()):
        if name == "transcript":
            events = value.get("events") or []
            exported[name] = {
                "schema": "collection.research-grade-transcript-hashes.v1",
                "event_hashes": [contracts.hash_bytes(contracts.canonical_json(e).encode()) for e in events],
            }
            continue
        clean, redactions = training_capture.sanitize_training_value(value)
        redacted = redacted or bool(redactions)
        exported[name] = clean
    if redacted:
        if "output" in exported:
            exported["output"] = {
                "scored_run_id": (artifacts["output"] or {}).get("scored_run_id"),
                "output_sha256": contracts.document_hash(artifacts["output"]),
                "redacted": True,
            }
        if isinstance(exported.get("classes"), list):
            exported["classes"] = [
                {k: v for k, v in item.items() if k not in ("source_evidence", "source_evidence_error")}
                | {"source_evidence": [], "redacted": True}
                for item in exported["classes"] if isinstance(item, dict)
            ]
    if isinstance(exported.get("summary"), dict):
        exported["summary"] = dict(exported["summary"], export_redacted=redacted)
    return exported


def persist_grade(objects, batch_id, job_id, record):
    """Store every grade artifact content-addressed next to the job's manifest."""
    from lab_arena.collection_workflow import store_artifact

    refs = {}
    for name in ("lease", "output", "classes", "ledger", "transcript"):
        if name in record:
            refs[name] = store_artifact(objects, batch_id, job_id, "research-grade-" + name, record[name])
    summary = {
        "schema": "collection.research-grade.v1",
        "grader": record["grader"],
        "artifacts": [{"artifact": name, **link} for name, link in sorted(refs.items())],
        **({"error": record["error"]} if "error" in record else {}),
        **({"platform_cost_microusd": record["ledger"]["committed_microusd"]} if "ledger" in record else {}),
    }
    refs["summary"] = store_artifact(objects, batch_id, job_id, "research-grade-summary", summary)
    return refs
