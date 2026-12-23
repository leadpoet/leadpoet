import unittest

from lab_arena.collection_sales_recovery_index import BATCHES, REVIEWED_PLAN_SHA256
from lab_arena.collection_sales_recovery_runtime import RecoveryContext, _link_for


def _row():
    return {
        "recovery_batch_id": "pool-" + "1" * 64,
        "recovery_slot": 0,
        "recovery_assignment": "sales-recovery-" + "2" * 64,
        "parent_batch": "pool-" + "3" * 64,
        "parent_slot": 4,
        "parent_job": "job-parent",
        "parent_assignment": "4" * 64,
        "parent_attempt": 1,
        "source_digest": "5" * 64,
        "request_hash": "6" * 64,
        "prior_turns": 0,
        "depth": 2,
        "provider_caps": [1500, 1500],
    }


def _context(row):
    return RecoveryContext(study=None, plan={"rows": [row]}, offers=(), _parents={}, _identity={})


class RecoveryRuntimeTests(unittest.TestCase):
    def test_cold_client_attests_before_child_claim(self):
        class Client:
            _identity = None

            def _pinned(self):
                self._identity = {}

        ctx = _context(_row())
        client = Client()
        with self.assertRaises(ValueError):
            ctx.require_identity(client._identity)
        ctx.verify_client(client)
        with self.assertRaises(ValueError):
            ctx.require_identity({"different": True})

    def test_reviewed_index_is_exact_first_turn_census(self):
        self.assertEqual(sum(BATCHES.values()), 27)
        self.assertEqual(len(BATCHES), 6)
        self.assertEqual(len(REVIEWED_PLAN_SHA256), 64)

    def test_admission_link_must_be_the_exact_sql_link_row(self):
        row = _row()
        expected = _link_for(row)
        job = {
            "batch_id": row["recovery_batch_id"],
            "slot": row["recovery_slot"],
            "attempt": 1,
            "sales_recovery_link": expected,
        }
        self.assertEqual(_context(row).admitted_link(job), expected)

    def test_missing_or_different_admission_link_fails_closed(self):
        mutations = (
            lambda job: job.pop("sales_recovery_link"),
            lambda job: job["sales_recovery_link"].update(parent_request_hash="f" * 64),
            lambda job: job["sales_recovery_link"].update(unreviewed="extra"),
            lambda job: job["sales_recovery_link"].update(slot="0"),
        )
        for mutate in mutations:
            row = _row()
            job = {
                "batch_id": row["recovery_batch_id"],
                "slot": row["recovery_slot"],
                "attempt": 1,
                "sales_recovery_link": _link_for(row),
            }
            mutate(job)
            with self.subTest(job=job), self.assertRaisesRegex(ValueError, "recovery link|recovery child"):
                _context(row).admitted_link(job)

    def test_child_slot_must_match_pinned_plan_row(self):
        row = _row()
        job = {
            "batch_id": row["recovery_batch_id"],
            "slot": 1,
            "attempt": 1,
            "sales_recovery_link": _link_for(row),
        }
        with self.assertRaisesRegex(ValueError, "outside the reviewed plan"):
            _context(row).admitted_link(job)
