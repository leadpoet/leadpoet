"""Offline checks for the private Opus archive companion. No native services needed."""
import runpy
import sys
import types
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import MagicMock, patch


def require(test, message):
    if not test:
        raise ValueError(message)


class OpusArchiveTest(unittest.TestCase):
    def setUp(self):
        def module(name, **attrs):
            result = types.ModuleType(name)
            result.__dict__.update(attrs)
            return result

        self.batch = "pool-" + "a" * 64
        self.slots = {}
        self.jobs, self.artifacts = [], {}
        for i in range(4):
            slot = dict(batch_id=self.batch, slot=i, scenario_id=f"Opus-s{i+1}", model="opus",
                        budget_microusd=192185, attempt=1, harness_commit="source", mode="live", price_microusd=0)
            self.slots[f"a{i}"] = slot
            job = dict(slot, job_id=f"j{i}", miner_hotkey="public-miner", status="accepted",
                       artifact_sha256=f"sha256:{i + 1:064x}")
            job.update(price_microusd=26, reward_rate_bps=13000)
            self.jobs.append(job)
            event = dict(id="eval-0", cost_microusd=20, vault_receipt={"signed": True}, response="{}",
                         request_sha256="r", response_sha256="s", generation_id=f"g{i}")
            self.artifacts[f"j{i}"] = dict(job_id=f"j{i}", slot=i, exchanges=[event], latency_ms=[30],
                                           settled_microusd=20)

        sales = module("lab_arena.collection_sales_workflows", _require=require)
        ranked = module("lab_arena.ranked_campaign", OPUS_56="opus")
        self.caps = [192185]
        studies = module("lab_arena.collection_sales_studies", OPUS_COMPARISONS={"study": ()},
                         opus_caps=lambda name: self.caps,
                         STUDIES={"study": {"batches": {self.batch: 4}}},
                         approved_opus_batch=lambda batch, model: batch == self.batch and model == "opus")
        def read(objects, batch, job, kind, link, limit):
            require(batch == self.batch and kind == "sales-evaluation" and
                    link["sha256"] == next(j["artifact_sha256"] for j in self.jobs if j["job_id"] == job),
                    "bad archive binding")
            return self.artifacts[job]

        workflow = module("lab_arena.collection_workflow", read_artifact=read)
        journal = module("lab_arena.collection_journal", WorkflowJournal=object)
        trust = module("lead_order_vault.trust", TrustError=type("TrustError", (Exception,), {}))
        arena = module("lab_arena", collection_sales_workflows=sales, ranked_campaign=ranked)
        arena.__path__ = []
        vault = module("lead_order_vault", trust=trust)
        vault.__path__ = []
        modules = {m.__name__: m for m in (arena, sales, ranked, studies, workflow, journal, vault, trust)}
        self.patch = patch.dict(sys.modules, modules)
        self.patch.start()
        self.addCleanup(self.patch.stop)
        path = Path(__file__).resolve().parents[2] / "scripts" / "export_sales_study.py"
        module_globals = runpy.run_path(str(path))
        self.export = module_globals["opus_rows"]
        self.ledger_rows = module_globals["opus_ledger_rows"]
        self.read_ledger = module_globals["read_opus_ledger"]

        def next_body(key, *, wave, job, exchanges, identity):
            require(wave == 1 and job["slot"] == self.slots[key]["slot"] and job["price_microusd"] == 0
                    and job["reward_rate_bps"] == 13000 and identity == "trusted"
                    and len(exchanges) == 1 and exchanges[0]["vault_receipt"] == {"signed": True}, "bad signature")
            return None

        self.study = types.SimpleNamespace(_study="study", _slots=self.slots, next_body=next_body)

    def collect(self, pilot=False):
        return list(self.export(self.study, "study", lambda _: self.jobs, None, "trusted", pilot=pilot))

    def test_full_and_pilot_keep_archive_provenance(self):
        rows = self.collect()
        self.assertEqual(len(rows), 4)
        self.assertEqual(rows[0]["archive"]["settled_microusd"], 20)
        self.assertEqual(rows[0]["archive"]["timing_source"], "native_sales_worker_monotonic_ms")
        self.assertNotIn("reserved_microusd", rows[0]["archive"])
        self.assertEqual(len(self.collect(pilot=True)), 2)

    def test_missing_failed_and_unconfirmed_stay_unresolved(self):
        self.jobs[0]["status"] = "failed"
        self.jobs.pop()
        self.artifacts["j1"]["settled_microusd"] = None
        self.artifacts["j2"]["exchanges"][0]["vault_receipt"] = {"signed": False}
        rows = self.collect()
        self.assertEqual([r["reason"] for r in rows],
                         ["job_not_accepted", "archive_unconfirmed", "archive_unconfirmed", "missing_job"])
        self.assertTrue(all("event" not in r for r in rows))

    def test_duplicate_and_mismatched_jobs_fail_closed(self):
        self.jobs.append(self.jobs[0])
        with self.assertRaises(ValueError):
            self.collect()
        self.jobs.pop()
        self.jobs[0]["harness_commit"] = "other"
        with self.assertRaises(ValueError):
            self.collect()

    def ledger_fixture(self):
        now = datetime(2026, 12, 28, tzinfo=timezone.utc)
        return [dict(job, request_id="eval-0", provider="openrouter", funding_bound=True,
                     request_sha256="a" * 64, response_sha256="b" * 64, http_status=200,
                     provider_id=f"g{i}", generation_unique=True, reserved_microusd=100,
                     cost_microusd=20, created_at=now, finished_at=now + timedelta(seconds=10))
                for i, job in enumerate(self.jobs)]

    def test_ledger_binds_price_and_separate_timing(self):
        rows = self.ledger_rows(self.study, "study", self.ledger_fixture())
        self.assertEqual(len(rows), 4)
        self.assertEqual(rows[0]["status"], "verified")
        self.assertEqual(rows[0]["ledger"]["cost_microusd"], 20)
        self.assertEqual(rows[0]["job_binding"]["original_price_microusd"], 0)
        self.assertEqual(rows[0]["job_binding"]["recorded_price_microusd"], 26)
        self.assertEqual(rows[0]["job_timing"]["elapsed_ms"], 10000)
        self.assertNotIn("funding_bound", rows[0]["ledger"])
        self.assertEqual(len(self.ledger_rows(self.study, "study", self.ledger_fixture()[:2], pilot=True)), 2)
        self.assertEqual(self.collect()[0]["job"]["price_microusd"], 26)

    def test_artifact_and_request_hash_formats_are_distinct(self):
        rows = self.ledger_fixture()
        rows[0]["artifact_sha256"] = "a" * 64
        rows[1]["request_sha256"] = "sha256:" + "a" * 64
        rows[2]["response_sha256"] = "sha256:" + "b" * 64
        found = self.ledger_rows(self.study, "study", rows)
        self.assertEqual([r["status"] for r in found], ["unresolved"] * 3 + ["verified"])

    def test_ledger_unpriced_failed_or_wrong_price_stays_unresolved(self):
        rows = self.ledger_fixture()
        rows[0]["cost_microusd"] = None
        rows[1]["status"] = "failed"
        rows[2]["price_microusd"] = 27
        rows[3]["reserved_microusd"] = 19
        result = self.ledger_rows(self.study, "study", rows)
        self.assertTrue(all(r["status"] == "unresolved" and r["ledger"] is None for r in result))
        missing = self.ledger_rows(self.study, "study", [])
        self.assertTrue(all(not r["integrity"]["job_bound"] for r in missing))

    def test_ledger_rejects_cross_scope_repeated_attempts_and_generations(self):
        for change in ("batch", "attempt", "duplicate", "generation", "global_generation", "pilot"):
            with self.subTest(change=change):
                rows = self.ledger_fixture()
                if change == "batch":
                    rows[0]["batch_id"] = "other"
                elif change == "attempt":
                    rows[0]["attempt"] = 2
                elif change == "duplicate":
                    rows.append(rows[0])
                elif change == "generation":
                    rows[1]["provider_id"] = rows[0]["provider_id"]
                elif change == "global_generation":
                    rows[0]["generation_unique"] = False
                with self.assertRaises(ValueError):
                    self.ledger_rows(self.study, "study", rows, pilot=change == "pilot")

    def test_exact_journal_ledger_and_one_reward_per_job(self):
        self.caps = [192185, 225608]
        for key, job in zip(self.slots, self.jobs):
            job["budget_microusd"] = self.slots[key]["budget_microusd"] = sum(self.caps)
        first = self.artifacts["j0"]
        first["exchanges"].append(dict(first["exchanges"][0], id="eval-1", generation_id="next", cost_microusd=11))
        first.update(latency_ms=[30, 35], settled_microusd=31)
        self.jobs[0]["price_microusd"] = 41
        prior = self.study.next_body
        def validate(key, **kwargs):
            if key != "a0":
                return prior(key, **kwargs)
            require([row["id"] for row in kwargs["exchanges"]] == ["eval-0", "eval-1"], "truncated")
        self.study.next_body = validate
        rows = self.ledger_fixture()
        rows.insert(1, dict(rows[0], request_id="eval-1", provider_id="next", cost_microusd=11))
        journal, second, *_ = self.collect()
        self.assertEqual(journal["archive"]["request_count"], 2)
        self.assertEqual(journal["archive"]["latency_ms"], [30, 35])
        self.assertEqual(second["archive"]["request_count"], 1)
        confirmed, *other = self.ledger_rows(self.study, "study", rows)
        self.assertEqual(confirmed["job_binding"]["recorded_price_microusd"], 41)
        self.assertEqual(confirmed["ledger"]["cost_microusd"], 31)
        self.assertEqual([c["cost_microusd"] for c in confirmed["ledger"]["calls"]], [20, 11])
        self.assertEqual(confirmed["job_timing"]["elapsed_ms"], 10000)
        self.assertEqual(len(other), 3)
        for change in (dict(request_id="eval-2"), dict(reserved_microusd=225609),
                       dict(cost_microusd=12), dict(funding_bound=False), dict(http_status=500)):
            bad = [rows[0], dict(rows[1], **change), *rows[2:]]
            self.assertEqual(self.ledger_rows(self.study, "study", bad)[0]["status"], "unresolved")
        for change in (dict(job_id="other"), dict(miner_hotkey="other"), dict(provider_id="g0"),
                       dict(artifact_sha256="sha256:" + "9"*64), dict(price_microusd=999)):
            with self.assertRaises(ValueError):
                self.ledger_rows(self.study, "study", [rows[0], dict(rows[1], **change), *rows[2:]])
        first["exchanges"].reverse()
        self.assertEqual(self.collect()[0]["status"], "unresolved")

    def test_readback_requires_read_only_transaction(self):
        db, cursor = MagicMock(), MagicMock()
        db.cursor.return_value.__enter__.return_value = cursor
        cursor.fetchone.return_value = ("off",)
        connection_module = types.ModuleType("scripts.arena_rds_migration")
        connection_module.connect = lambda port, ca: db
        with patch.dict(sys.modules, {"scripts": types.ModuleType("scripts"),
                                     "scripts.arena_rds_migration": connection_module}):
            with self.assertRaisesRegex(ValueError, "read-only"):
                self.read_ledger(self.study, "study", 1234, "unused", pilot=True)
        self.assertEqual(cursor.execute.call_count, 4)
        db.close.assert_called_once()

    def test_readback_binds_exact_batch_and_pilot_range(self):
        db, cursor = MagicMock(), MagicMock()
        db.cursor.return_value.__enter__.return_value = cursor
        cursor.fetchone.return_value = ("on",)
        rows = self.ledger_fixture()[:2]
        keys = tuple(rows[0])
        cursor.description = [types.SimpleNamespace(name=k) for k in keys]
        cursor.__iter__.return_value = iter(tuple(row[k] for k in keys) for row in rows)
        connection_module = types.ModuleType("scripts.arena_rds_migration")
        connection_module.connect = lambda port, ca: db
        with patch.dict(sys.modules, {"scripts": types.ModuleType("scripts"),
                                     "scripts.arena_rds_migration": connection_module}):
            result = self.read_ledger(self.study, "study", 1234, "unused", pilot=True)
        self.assertTrue(all(row["status"] == "verified" for row in result))
        sql, args = cursor.execute.call_args.args
        self.assertIn("LEFT JOIN public.collection_call_receipts", sql)
        self.assertEqual(args, (self.batch, 2))
        db.close.assert_called_once()

    def test_archive_accepts_missing_optional_rpc_rate(self):
        self.jobs[0].pop("reward_rate_bps")
        result = self.collect(pilot=True)
        self.assertEqual(result[0]["status"], "archived")
        self.assertNotIn("reward_rate_bps", result[0]["job"])


if __name__ == "__main__":
    unittest.main()
