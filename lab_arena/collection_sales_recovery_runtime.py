"""Private, read-only reconstruction for the held Sales 1000 recovery worker."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path

from lead_order_vault import trust

from lab_arena import collection_sales_recovery as recovery
from lab_arena import collection_sales_recovery_index as index
from lab_arena import collection_sales_workflows as sales
from lab_arena import ranked_campaign as ranked

PARENT_EVIDENCE_SCHEMA = "sales-1000-recovery-parent-evidence-v1"
PARENT_JOB_FIELDS = frozenset({
    "job_id", "batch_id", "slot", "model", "attempt", "status", "miner_hotkey",
})
PARENT_CALL_FIELDS = frozenset({
    "job_id", "request_id", "provider", "provider_id", "request_hash", "response_hash",
    "http_status", "cost_microusd", "vault_receipt",
})


@dataclass(frozen=True)
class RecoveryContext:
    study: sales.SalesWorkflows
    plan: dict
    offers: tuple
    _parents: dict
    _identity: dict
    history_offers: tuple = ()

    def verify_client(self, client):
        """Establish the normal attested connection before committing a child lease."""
        client._pinned()
        self.require_identity(client._identity)

    def require_identity(self, identity):
        if type(identity) is not dict or identity != self._identity:
            raise ValueError("attested vault identity differs from signed parent evidence")

    def offer(self, spec, *, history_bound_continuation=False):
        """Require a byte-equivalent first-turn or explicitly selected history offer."""
        if type(history_bound_continuation) is not bool:
            raise ValueError("invalid Sales recovery offer mode")
        candidates = self.history_offers if history_bound_continuation else self.offers
        if history_bound_continuation and self.plan.get("history_bound_continuation") is not True:
            raise ValueError("history-bound recovery is not part of the reviewed plan")
        for candidate in candidates:
            if candidate.batch_id == spec.batch_id and candidate.raw == spec.raw:
                return candidate
        raise ValueError("recovery offer is not in the reviewed held plan")

    def parent_context(self, row):
        if type(row) is not dict or row.get("prior_turns") != 0:
            raise ValueError("history-bound recovery remains held")
        context = self._parents.get(row.get("parent_assignment"))
        if context is None:
            raise ValueError("signed parent failure context is unavailable")
        return context

    def history_parent_context(self, row, objects):
        """Load only the seven signed successful responses from parent journals.

        The private staged parent evidence supplies assignment, receipt, route,
        and source hashes only. Successful response bodies are read from the
        existing immutable WorkflowJournal; no response body is copied into the
        plan or staged input.
        """
        if (
            type(row) is not dict
            or type(row.get("prior_turns")) is not int
            or row["prior_turns"] <= 0
            or self.plan.get("history_bound_continuation") is not True
        ):
            raise ValueError("reviewed history-bound parent context is unavailable")
        context = self._parents.get(row.get("parent_assignment"))
        if context is None or type(context.get("source_events")) is not list:
            raise ValueError("signed parent failure context is unavailable")
        source_events = context["source_events"]
        prior = row["prior_turns"]
        if (
            context["original_job"].get("job_id") != row.get("parent_job")
            or context["original_job"].get("batch_id") != row.get("parent_batch")
            or len(source_events) != prior + 1
            or ranked.digest(source_events) != row.get("source_digest")
        ):
            raise ValueError("history parent source binding differs from the reviewed row")

        from lab_arena.collection_journal import WorkflowJournal

        journal = WorkflowJournal(objects, row["parent_batch"], row["parent_job"])
        successful = []
        for turn in range(prior):
            saved = journal._read_saved(f"sales-turn-{turn}")
            if (
                type(saved) is not dict
                or saved.get("status") != 200
                or type(saved.get("exchange")) is not dict
                or saved["exchange"].get("id") != f"eval-{turn}"
                or source_events[turn][5] != f"eval-{turn}"
                or saved["exchange"].get("request_sha256") != source_events[turn][6]
                or saved["exchange"].get("generation_id") != source_events[turn][8]
                or type(saved["exchange"].get("response")) is not str
                or type(saved["exchange"].get("vault_receipt")) is not dict
                or recovery._receipt_digest(saved["exchange"]["vault_receipt"]) != source_events[turn][10]
            ):
                raise ValueError("saved parent WorkflowJournal turn differs from the signed inventory")
            successful.append(saved["exchange"])
        return {
            "original_job": context["original_job"],
            "source_events": source_events,
            "successful_exchanges": successful,
            "failed_exchange": context["failed_exchange"],
        }

    def admitted_link(self, job):
        """Validate the immutable link included by the atomic native claim RPC."""
        if type(job) is not dict:
            raise ValueError("native recovery child lease is missing")
        row = next(
            (
                row
                for row in self.plan["rows"]
                if row["recovery_batch_id"] == job.get("batch_id")
                and row["recovery_slot"] == job.get("slot")
            ),
            None,
        )
        if row is None:
            raise ValueError("native recovery child is outside the reviewed plan")
        link = job.get("sales_recovery_link")
        expected = _link_for(row)
        if type(link) is not dict or set(link) != set(expected):
            raise ValueError("atomic native claim did not return the exact recovery link")
        if any(type(link[key]) is not type(value) or link[key] != value for key, value in expected.items()):
            raise ValueError("atomic native claim recovery link differs from the plan")
        recovery._check_replacement_claim(
            row,
            job,
            history_bound_continuation=row["prior_turns"] > 0,
            new_claim=True,
        )
        return link


def _read_json(path: Path, maximum: int):
    if path.is_symlink() or not path.is_file():
        raise ValueError("private recovery input is not a regular file")
    raw = path.read_bytes()
    if not raw or len(raw) > maximum:
        raise ValueError("private recovery input size is invalid")
    try:
        return raw, json.loads(raw)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("private recovery input is invalid JSON") from exc


def _json_bytes(value):
    return (json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False) + "\n").encode("utf-8")


def stage_worker_inputs(source_root, target_root):
    """Stage only pinned recovery inputs and minimal parent evidence, offline.

    Existing targets are accepted only when every expected byte matches. The
    source checkpoint is never copied; response bodies and unrelated records
    are omitted from the staged parent evidence.
    """
    source = Path(source_root)
    target = Path(target_root)
    if source.is_symlink() or not source.is_dir() or target.is_symlink():
        raise ValueError("private Sales recovery source or target is unavailable")
    inventory_bytes, inventory_rows = _read_json(source / "recovery32-held-v1.json", 4 << 20)
    if hashlib.sha256(inventory_bytes).hexdigest() != recovery.INVENTORY_SHA256 or type(inventory_rows) is not list:
        raise ValueError("private recovery inventory digest differs")
    evidence_dir = source / "corrected-wave2-2931" / "collection" / "evidence"
    if evidence_dir.is_symlink() or not evidence_dir.is_dir():
        raise ValueError("private parent evidence directory is unavailable")
    checkpoint_paths = sorted(evidence_dir.glob("checkpoint*.json"))
    if len(checkpoint_paths) != 1:
        raise ValueError("private parent evidence checkpoint is ambiguous")
    _, checkpoint = _read_json(checkpoint_paths[0], 128 << 20)
    if type(checkpoint) is not dict or type(checkpoint.get("identity")) is not dict:
        raise ValueError("private parent checkpoint is incomplete")
    templates, _ = _read_json(source / "corrected-1072" / "templates.json", 4 << 20)
    design, _ = _read_json(source / "corrected-1072" / "design.json", 64 << 10)
    study = sales.SalesWorkflows(templates, design)
    needed_jobs = {record[3] for record in inventory_rows if type(record) is list and len(record) == 13}
    needed_calls = {(record[3], record[5]) for record in inventory_rows if type(record) is list and len(record) == 13}
    if len(needed_jobs) != recovery.MAX_ASSIGNMENTS or len(needed_calls) != 39:
        raise ValueError("private parent recovery census differs")
    jobs_by_id = {job.get("job_id"): job for job in checkpoint.get("jobs", []) if type(job) is dict}
    calls_by_key = {
        (call.get("job_id"), call.get("request_id")): call
        for call in checkpoint.get("calls", [])
        if type(call) is dict
    }
    if not needed_jobs <= jobs_by_id.keys() or not needed_calls <= calls_by_key.keys():
        raise ValueError("private parent evidence is incomplete")
    jobs = []
    for job_id in sorted(needed_jobs):
        source_job = jobs_by_id[job_id]
        if not PARENT_JOB_FIELDS <= set(source_job):
            raise ValueError("private parent job fields are incomplete")
        jobs.append({key: source_job[key] for key in PARENT_JOB_FIELDS})
    calls = []
    for job_id, request_id in sorted(needed_calls):
        source_call = calls_by_key[(job_id, request_id)]
        if not PARENT_CALL_FIELDS <= set(source_call):
            raise ValueError("private parent call fields are incomplete")
        call = {key: source_call[key] for key in PARENT_CALL_FIELDS}
        if type(call["vault_receipt"]) is not dict:
            raise ValueError("private signed parent receipt is missing")
        calls.append(call)
    staged = {
        "schema": PARENT_EVIDENCE_SCHEMA,
        "identity": checkpoint["identity"],
        "jobs": jobs,
        "calls": calls,
    }
    rows, _ = _build_parent_rows(study, inventory_rows, staged)
    plan = recovery.prepare_plan(
        study,
        {"status": "held", "submission_allowed": False, "rows": rows},
        verified_inventory_sha256=hashlib.sha256(inventory_bytes).hexdigest(),
        history_bound_continuation=True,
    )
    if plan.get("plan_sha256") != index.REVIEWED_PLAN_SHA256:
        raise ValueError("reviewed recovery plan hash differs")
    files = {
        "recovery32-held-v1.json": inventory_bytes,
        "parent-evidence.json": _json_bytes(staged),
        "corrected-1072/templates.json": templates,
        "corrected-1072/design.json": design,
    }
    if target.exists():
        expected_paths = {target / relative: content for relative, content in files.items()}
        actual_paths = {path for path in target.rglob("*") if path.is_file()}
        if actual_paths != set(expected_paths) or any(path.is_symlink() for path in target.rglob("*")):
            raise ValueError("staged recovery directory differs from its pinned contents")
        if any(path.read_bytes() != content for path, content in expected_paths.items()):
            raise ValueError("staged recovery inputs differ from their pinned contents")
        return {"jobs": len(jobs), "calls": len(calls), "reused": True}
    if not target.parent.is_dir() or target.parent.is_symlink():
        raise ValueError("private worker input parent is unavailable")
    target.mkdir(mode=0o700)
    for relative, content in files.items():
        path = target / relative
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
    os.chmod(target, 0o700)
    return {"jobs": len(jobs), "calls": len(calls), "reused": False}


def _link_for(row):
    return {
        "batch_id": row["recovery_batch_id"],
        "slot": row["recovery_slot"],
        "recovery_assignment_id": row["recovery_assignment"],
        "parent_batch_id": row["parent_batch"],
        "parent_slot": row["parent_slot"],
        "parent_job_id": row["parent_job"],
        "parent_assignment_id": row["parent_assignment"],
        "parent_attempt": row["parent_attempt"],
        "parent_source_digest": row["source_digest"],
        "parent_request_hash": row["request_hash"],
        "first_recovery_turn": row["prior_turns"],
        "workflow_depth": row["depth"],
        "per_turn_provider_caps_microusd": list(row["provider_caps"]),
    }


def _source_event(record, call, identity, job, request_id, model, turn):
    if type(record) is not list or len(record) != 13:
        raise ValueError("signed parent event shape differs")
    if type(call) is not dict or type(call.get("vault_receipt")) is not dict:
        raise ValueError("signed parent receipt is missing")
    receipt = call["vault_receipt"]
    if recovery._receipt_digest(receipt) != record[10]:
        raise ValueError("signed parent receipt differs from pinned inventory")
    doc = trust.verify_signed(identity, receipt)
    if (
        doc.get("provider") != "openrouter"
        or doc.get("method") != "POST"
        or doc.get("outcome") != "response"
        or doc.get("standing_job") != job.get("job_id")
        or doc.get("miner_hotkey") != job.get("miner_hotkey")
        or doc.get("standing_request") != request_id
        or doc.get("request_sha256") != call.get("request_hash")
        or call.get("request_hash") != record[6]
        or doc.get("response_sha256") != call.get("response_hash")
        or doc.get("generation_id") != call.get("provider_id")
        or doc.get("response_status") != record[7]
        or call.get("http_status") != record[7]
        or call.get("request_id") != request_id
        or call.get("job_id") != job.get("job_id")
        or call.get("provider") != "openrouter"
        or record[2] != model
        or record[3] != job.get("job_id")
        or record[4] != 1
        or record[5] != request_id
        or record[8] != call.get("provider_id")
        or record[9] is not True
        or type(record[11]) is not int
        or record[11] < 1
        or type(record[12]) is not int
        or record[12] < 1
        or type(turn) is not int
    ):
        raise ValueError("signed parent event binding differs")
    return doc


def _build_parent_rows(study, inventory_rows, checkpoint):
    jobs = checkpoint.get("jobs")
    calls = checkpoint.get("calls")
    identity = checkpoint.get("identity")
    if (type(checkpoint) is not dict or checkpoint.get("schema") != PARENT_EVIDENCE_SCHEMA
            or set(checkpoint) != {"schema", "identity", "jobs", "calls"}
            or type(jobs) is not list or type(calls) is not list or type(identity) is not dict):
        raise ValueError("signed parent checkpoint is incomplete")
    if any(type(job) is not dict or set(job) != PARENT_JOB_FIELDS for job in jobs):
        raise ValueError("staged parent job disclosures exceed the reviewed fields")
    if any(type(call) is not dict or set(call) != PARENT_CALL_FIELDS or "response" in call for call in calls):
        raise ValueError("staged parent call disclosures exceed the reviewed fields")
    jobs_by_id = {job.get("job_id"): job for job in jobs if type(job) is dict}
    calls_by_key = {
        (call.get("job_id"), call.get("request_id")): call
        for call in calls
        if type(call) is dict
    }
    if len(jobs_by_id) != len(jobs) or len(calls_by_key) != len(calls):
        raise ValueError("signed parent checkpoint has duplicate keys")
    manifests = {"pool-" + ranked.digest(manifest): manifest for manifest in study.manifests()}
    groups = defaultdict(list)
    for record in inventory_rows:
        if type(record) is not list or len(record) != 13:
            raise ValueError("signed parent inventory row shape differs")
        groups[(record[0], record[1])].append(record)
    if len(groups) != recovery.MAX_ASSIGNMENTS or sum(map(len, groups.values())) != 39:
        raise ValueError("signed parent failure census differs")

    rows = []
    parents = {}
    opening_counts = Counter()
    for (batch_id, slot), events in sorted(groups.items()):
        manifest = manifests.get(batch_id)
        if manifest is None or type(slot) is not int or not 0 <= slot < len(manifest["cases"]):
            raise ValueError("signed parent slot is outside the frozen roster")
        case = manifest["cases"][slot]
        arm = manifest["arms"][0]
        model = arm["model"]
        assignment = case["assignment"]
        if assignment not in study._positions:
            raise ValueError("signed parent assignment is outside the frozen study")
        parent_job_id = events[0][3]
        stored_job = jobs_by_id.get(parent_job_id)
        case_index = study._positions[assignment][1]
        depth = len(study._cases[case_index]["turns"])
        if (
            type(stored_job) is not dict
            or stored_job.get("batch_id") != batch_id
            or stored_job.get("slot") != slot
            or stored_job.get("model") != model
            or stored_job.get("attempt") != 1
            or stored_job.get("status") != "failed"
            or not isinstance(stored_job.get("miner_hotkey"), str)
            or not stored_job["miner_hotkey"]
            or len(events) > depth
        ):
            raise ValueError("signed parent job differs from the frozen assignment")
        job = {
            **study._slots[assignment],
            "job_id": parent_job_id,
            "miner_hotkey": stored_job["miner_hotkey"],
            "reward_rate_bps": 13000,
        }
        study.check_slot(assignment, job)
        first_body = study.next_body(
            assignment,
            wave=2,
            job={**study._slots[assignment], "reward_rate_bps": 13000},
            exchanges=[],
            identity=None,
        )
        if ranked.digest(first_body) != events[0][6]:
            raise ValueError("signed parent opening differs from the frozen workflow")

        for turn, record in enumerate(events):
            request_id = f"eval-{turn}"
            call = calls_by_key.get((parent_job_id, request_id))
            if call is None or record[:5] != events[0][:5] or record[5] != request_id:
                raise ValueError("signed parent turn sequence differs")
            if turn + 1 < len(events) and record[7] != 200:
                raise ValueError("signed parent successful history is incomplete")
            _source_event(record, call, identity, job, request_id, model, turn)
            if turn + 1 < len(events):
                charge = call.get("cost_microusd")
                if type(charge) is not int or charge <= 0:
                    raise ValueError("signed parent successful turn lacks settled billing")

        last = events[-1]
        failure_status = recovery.FAILURE_STATUS.get(model)
        if last[7] != failure_status or calls_by_key[(parent_job_id, last[5])].get("cost_microusd") is not None:
            raise ValueError("signed parent failure is not eligible for recovery")
        prior = len(events) - 1
        opening = prior == 0 and opening_counts[model] < 2
        if opening:
            opening_counts[model] += 1
        row = {
            "assignment": assignment,
            "first_recovery_turn": prior,
            "held": True,
            "model": model,
            "opening": opening,
            "original_job": parent_job_id,
            "parent_batch": batch_id,
            "parent_slot": slot,
            "prior_turns": prior,
            "provider_caps": study._arms[model]["per_turn_provider_microusd"][prior:depth],
            "request_hash": last[6],
            "source_digest": ranked.digest(events),
        }
        rows.append(row)
        call = calls_by_key[(parent_job_id, last[5])]
        parents[assignment] = {
            "original_job": job,
            "source_events": events,
            "successful_exchanges": [] if prior == 0 else None,
            "failed_exchange": {
                "id": last[5],
                "request_sha256": call["request_hash"],
                "response_sha256": call["response_hash"],
                "generation_id": call["provider_id"],
                "vault_receipt": call["vault_receipt"],
                "cost_microusd": None,
            },
        }
    if opening_counts != Counter({model: 2 for model in recovery.MODEL_COUNTS}):
        raise ValueError("recovery opening inventory differs")
    return rows, parents


def load_held_recovery(private_root, *, reviewed_plan_sha256=index.REVIEWED_PLAN_SHA256):
    """Rebuild the reviewed held plan from private signed evidence without dispatch."""
    root = Path(private_root)
    if root.is_symlink() or not root.is_dir():
        raise ValueError("private Sales recovery root is unavailable")
    inventory_path = root / "recovery32-held-v1.json"
    inventory_bytes, inventory_rows = _read_json(inventory_path, 4 << 20)
    if hashlib.sha256(inventory_bytes).hexdigest() != recovery.INVENTORY_SHA256:
        raise ValueError("private recovery inventory digest differs")
    if type(inventory_rows) is not list:
        raise ValueError("private recovery inventory shape differs")

    templates, _ = _read_json(root / "corrected-1072" / "templates.json", 4 << 20)
    design, _ = _read_json(root / "corrected-1072" / "design.json", 64 << 10)
    study = sales.SalesWorkflows(templates, design)
    _, checkpoint = _read_json(root / "parent-evidence.json", 32 << 20)

    rows, parents = _build_parent_rows(study, inventory_rows, checkpoint)
    plan = recovery.prepare_plan(
        study,
        {"status": "held", "submission_allowed": False, "rows": rows},
        verified_inventory_sha256=hashlib.sha256(inventory_bytes).hexdigest(),
        history_bound_continuation=True,
    )
    if plan.get("plan_sha256") != reviewed_plan_sha256 or reviewed_plan_sha256 != index.REVIEWED_PLAN_SHA256:
        raise ValueError("reviewed recovery plan hash differs")
    offers = tuple(recovery.held_offers(plan, reviewed_plan_sha256=reviewed_plan_sha256))
    counts = {offer.batch_id: len(offer.slots) for offer in offers}
    if counts != index.BATCHES or sum(counts.values()) != 27:
        raise ValueError("reviewed first-turn recovery offer census differs")
    history_offers = tuple(recovery.held_history_offers(plan, reviewed_plan_sha256=reviewed_plan_sha256))
    history_counts = {offer.batch_id: len(offer.slots) for offer in history_offers}
    if history_counts != index.HISTORY_BATCHES or sum(history_counts.values()) != 5:
        raise ValueError("reviewed history-bound recovery offer census differs")
    return RecoveryContext(study=study, plan=plan, offers=offers, history_offers=history_offers, _parents=parents,
                           _identity=checkpoint["identity"])
