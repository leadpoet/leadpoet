from __future__ import annotations

import hashlib
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from lab_arena import ranked_campaign as ranked
from lab_arena import collection_sales_recovery as recovery
from lab_arena import collection_sales_recovery_index as index
from lab_arena import collection_sales_recovery_runtime as runtime
from lab_arena import collection_sales_worker as worker
from lab_arena import collection_sales_workflows as sales


class JournalBoundaryTests(unittest.TestCase):
    def test_prior_successes_are_loaded_only_from_saved_workflow_journal(self):
        receipt = {"proof": "signed"}
        receipt_digest = recovery._receipt_digest(receipt)
        parent_batch = "pool-" + "a" * 64
        parent_job_id = "parent-job"
        parent_assignment = "b" * 64
        req_hash = "c" * 64
        generation = "parent-generation"
        source_success = [parent_batch, 0, recovery.PRIOR_MODEL, parent_job_id, 1,
                          "eval-0", req_hash, 200, generation, True, receipt_digest, 10, 20]
        failure_receipt = {"failure": "signed"}
        source_failure = [parent_batch, 0, recovery.PRIOR_MODEL, parent_job_id, 1,
                          "eval-1", "d" * 64, 429, "failure-generation", True,
                          recovery._receipt_digest(failure_receipt), 10, 20]
        source_events = [source_success, source_failure]
        saved_exchange = {
            "id": "eval-0",
            "request_sha256": req_hash,
            "response_sha256": hashlib.sha256(b"saved reply").hexdigest(),
            "generation_id": generation,
            "response": "saved reply",
            "vault_receipt": receipt,
        }
        original_job = {"job_id": parent_job_id, "batch_id": parent_batch, "miner_hotkey": "miner"}
        failed_exchange = {"id": "eval-1", "vault_receipt": failure_receipt, "cost_microusd": None}
        row = {
            "parent_assignment": parent_assignment,
            "parent_batch": parent_batch,
            "parent_job": parent_job_id,
            "prior_turns": 1,
            "source_digest": ranked.digest(source_events),
        }
        context = runtime.RecoveryContext(
            study=None,
            plan={"history_bound_continuation": True},
            offers=(),
            history_offers=(),
            _parents={parent_assignment: {
                "original_job": original_job,
                "source_events": source_events,
                "successful_exchanges": None,
                "failed_exchange": failed_exchange,
            }},
            _identity={},
        )
        reads = []

        class FakeJournal:
            def __init__(self, objects, batch, run_id):
                self.coordinates = (batch, run_id)

            def _read_saved(self, kind):
                reads.append(kind)
                return {"status": 200, "exchange": saved_exchange}

        with patch("lab_arena.collection_journal.WorkflowJournal", FakeJournal):
            result = context.history_parent_context(row, object())
        self.assertEqual(reads, ["sales-turn-0"])
        self.assertEqual(result["successful_exchanges"], [saved_exchange])
        self.assertEqual(result["failed_exchange"], failed_exchange)
        self.assertEqual(result["source_events"], source_events)

        row["source_digest"] = "f" * 64
        with self.assertRaisesRegex(ValueError, "source binding differs"):
            context.history_parent_context(row, object())

    def test_scoped_readiness(self):
        from scripts.collection_evaluation_readiness import _sales_commitments
        self.assertEqual(len(_sales_commitments(index.HISTORY_BATCHES)), 5)
        self.assertEqual(len(_sales_commitments(index.BATCHES)), 27)
        self.assertFalse(index.BATCHES.keys() & index.HISTORY_BATCHES.keys())

    def test_worker_preserves_parent_turn_request_id(self):
        model = recovery.PRIOR_MODEL
        batch = "pool-" + "c" * 64
        assignment = "sales-recovery-" + "a" * 64
        row = {
            "recovery_assignment": assignment,
            "parent_assignment": "b" * 64,
            "recovery_batch_id": batch,
            "recovery_slot": 0,
            "model": model,
            "revision": "pinned-revision",
            "route": "google-vertex/global",
            "prior_turns": 1,
            "depth": 2,
            "provider_caps": [10],
            "budget_microusd_per_assignment": 10,
        }
        case = {"assignment": assignment, "parent_assignment": row["parent_assignment"]}
        spec = SimpleNamespace(
            batch_id=batch,
            raw={"revisions": {model: row["revision"]}},
            routes={model: row["route"]},
            slots=[(case,)],
        )
        job = {
            "job_id": "child-job",
            "slot": 0,
            "attempt": 1,
            "batch_id": batch,
            "scenario_id": "SalesRecovery32d2t1-s1",
            "model": model,
            "miner_hotkey": "miner",
            "owner_coldkey": "owner",
            "budget_microusd": 10,
        }
        state = {"settled": 0, "used": 0}

        class Adapter:
            routes = spec.routes
            versions = {model: row["revision"]}
            objects = object()
            pricing = object()

            def __init__(self):
                self.job = job

            def usage(self):
                providers = {"openrouter": {"used": state["used"], "inflight": 0}} if state["used"] else {}
                return {
                    "settled_microusd": state["settled"],
                    "reserved_or_uncertain_microusd": 0,
                    "inflight_calls": 0,
                    "providers": providers,
                }

            def _call(self, request_id, provider, url, wire, reserve, *, model, timeout):
                raw = b"synthetic response"
                self.record_exchange(
                    request_id,
                    hashlib.sha256(wire).hexdigest(),
                    hashlib.sha256(raw).hexdigest(),
                    200,
                    1,
                    "synthetic-generation",
                    wire,
                    raw,
                    vault_receipt={"synthetic": True},
                )
                state["settled"], state["used"] = 1, 1
                return raw.decode()

        saved = []

        class FakeJournal:
            def __init__(self, objects, batch_id, job_id):
                self.coordinates = (batch_id, job_id)

            def save(self, kind, value):
                saved.append((kind, value))

        adapter = Adapter()
        settled_calls = []

        def settled(*args, **kwargs):
            settled_calls.append(kwargs.get("history_bound_continuation"))
            if len(settled_calls) == 1:
                return {"request_id": "eval-1", "body": {"messages": [], "provider": {"only": [row["route"]]}}}
            return {"state": "finished"}

        history_lookup = lambda requested, objects: {"source": "workflow-journal"}
        with (
            patch.object(worker.recovery, "held_history_offers", return_value=[spec]),
            patch.object(worker.recovery, "settled_next", side_effect=settled),
            patch.object(worker.broker, "max_openrouter_cost_microusd", return_value=1),
            patch.object(worker, "WorkflowJournal", FakeJournal),
            patch.object(worker, "_parse", side_effect=lambda value: value),
        ):
            result = worker.collect_recovery(
                spec,
                study=object(),
                plan={"rows": [row]},
                adapter=adapter,
                owner_lookup=lambda hotkey: SimpleNamespace(coldkey="owner"),
                verified_identity=lambda: {},
                reviewed_plan_sha256=index.REVIEWED_PLAN_SHA256,
                parent_context_lookup=lambda requested: self.fail("zero-history lookup used"),
                recovery_link_lookup=lambda claimed: {"batch_id": batch},
                history_bound_continuation=True,
                history_parent_context_lookup=history_lookup,
            )
        self.assertEqual(settled_calls, [True, True])
        self.assertEqual(result["state"], "finished")
        self.assertEqual(result["exchanges"][0]["id"], "eval-1")
        self.assertEqual(saved[0][0], "sales-recovery-turn-0")


if __name__ == "__main__":
    unittest.main()


def test_history_selection_requires_live_readiness(monkeypatch):
    import json
    import pytest
    from scripts import queue_priority

    checked = []
    monkeypatch.setattr(queue_priority, "_ready_batches", lambda ids: checked.append(ids))
    windows = [(json.dumps({"scope": "sales468-frozen-tail", "slots": [[batch, 0]]}), 1)
               for batch in index.HISTORY_BATCHES]
    queue_priority._guard(windows, True)
    assert checked == [set(index.HISTORY_BATCHES)]
    unknown = json.dumps({"scope": "sales468-unknown", "slots": [["pool-" + "f" * 64, 0]]})
    with pytest.raises(queue_priority.QueuePriorityError, match="Unknown or held"):
        queue_priority._guard(windows + [(unknown, 1)], True)
    assert len(checked) == 1


def test_claim_scenario_matches_every_registered_slot_and_turn():
    from pathlib import Path
    import re

    registration = next((Path(__file__).resolve().parents[2] / "scripts").glob("1105-sales-*.sql"))
    rows = re.findall(r"\('(pool-[a-f0-9]{64})', (\d+), '(SalesRecovery32d(\d+)t(\d+)-s\d+)'",
                      registration.read_text())
    assert len(rows) == 32 and {int(item[4]) for item in rows} == {0, 1, 3}
    for batch, slot, scenario, depth, prior in rows:
        slot, prior = int(slot), int(prior)
        assert (batch in index.HISTORY_BATCHES) == (prior > 0)
        row = dict(recovery_slot=slot, prior_turns=prior, depth=int(depth), recovery_assignment="case")
        manifest = dict(first_turn=prior, cases=[{}] * slot + [dict(assignment="case", scenario_id=scenario)])
        job = dict(scenario_id=scenario)
        assert recovery._matches_recovery_scenario(manifest, row, job)
        wrong = dict(scenario_id=scenario.replace(f"t{prior}-", f"t{int(not prior)}-"))
        assert not recovery._matches_recovery_scenario(manifest, row, wrong)
        assert not recovery._matches_recovery_scenario(manifest, dict(row, prior_turns=prior + 1), job)
