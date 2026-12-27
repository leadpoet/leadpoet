import json
import subprocess
import sys
import tempfile
import unittest
from decimal import Decimal
from pathlib import Path

from tools.miner_training.lium import prefilter, read_inventory


def node(n=1, **changes):
    row = dict(id=f"00000000-0000-0000-0000-{n:012d}", gpu_class="H100", gpu_count=2,
               available_gpu_count=2, is_whole_host_free=True, has_no_pending_rental=True,
               spot_offer_only=False, tier="secure", active=True, is_responsive=True,
               specs={"gpu": {"count": 2}, "tdx_attestation_passed": True, "is_spot": False},
               price_per_gpu=Decimal("2.5"))
    return dict(row, **changes)


def screen(rows, **changes):
    args = dict(gpu_type="H100", gpu_count=2, max_usd_per_gpu_hour=Decimal("3"),
                hours=Decimal("2"), max_compute_usd=Decimal("12"))
    return prefilter(rows, **dict(args, **changes))


class LiumInventoryTest(unittest.TestCase):
    def test_only_complete_cvm_nodes_within_both_caps(self):
        base = node()["specs"]
        rows = [node(1), node(2, gpu_class="H100 SXM"), node(3, gpu_count=4),
                node(4, available_gpu_count=1), node(5, available_gpu_count=None),
                node(6, specs=dict(base, tdx_attestation_passed=1)),
                node(7, specs=dict(base, tdx_attestation_passed=False, tdx_host_supported=True)),
                node(8, price_per_gpu=Decimal("3.1")), node(9, price_per_gpu=Decimal("2.9"))]
        result = screen(rows, max_compute_usd=Decimal("11"), confidential=True)
        self.assertEqual([r["executor_id"] for r in result["candidates"]], [rows[0]["id"]])
        self.assertEqual(Decimal(result["candidates"][0]["estimated_compute_usd"]), Decimal("10"))
        self.assertEqual(sum(result["rejected"].values()), 8)
        self.assertEqual(result["rejected"]["price_above_ceiling"], 2)
        self.assertEqual(result["total_listed"], 9)
        self.assertEqual(result["cvm_listed"], 7)
        self.assertFalse(result["authorization"])

    def test_invalid_or_inconsistent_fields_are_rejected(self):
        rows = [node(1, price_per_gpu=True), node(2, price_per_gpu=None),
                node(3, specs={"gpu": {"count": 1}}), node(4, gpu_count=True),
                node(5, available_gpu_count=True), {"id": "invalid"}, None]
        result = screen(rows)
        self.assertEqual(result["candidates"], [])
        self.assertEqual(sum(result["rejected"].values()), len(rows))
        self.assertEqual(result["rejected"]["gpu_spec_count_unknown_or_mismatch"], 1)

    def test_pending_spot_responsiveness_and_cvm_require_explicit_evidence(self):
        base = node()["specs"]
        rows = [node(1, has_no_pending_rental=False), node(2, has_no_pending_rental=None),
                node(3, spot_offer_only=True), node(4, specs=dict(base, is_spot=True)),
                node(5, tier="spot"), node(6, is_responsive=None), node(7, is_responsive=False),
                node(8, is_whole_host_free=False), node(9, specs=dict(base, tdx_attestation_passed=False))]
        result = screen(rows, confidential=True)
        self.assertEqual(result["candidates"], [])
        self.assertEqual(result["rejected"]["pending_rental_or_unknown"], 2)
        self.assertEqual(result["rejected"]["non_spot_status_unknown_or_false"], 3)
        self.assertEqual(result["rejected"]["offline_or_invalid_liveness"], 1)
        self.assertEqual(result["rejected"]["responsiveness_unknown_or_false"], 1)
        self.assertEqual(result["rejected"]["cvm_label_missing_or_false"], 1)

    def test_duplicates_fail_the_entire_snapshot(self):
        with self.assertRaisesRegex(ValueError, "duplicate executor"):
            screen([node(), node(gpu_type="other")])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "inventory.json"
            for raw in ('[{"id":1,"id":2}]', '[{"price_per_gpu":NaN}]'):
                path.write_text(raw, encoding="utf-8")
                with self.assertRaises(ValueError):
                    read_inventory(path)

    def test_reject_bad_constraints_and_sort_by_cost(self):
        for changes in (dict(gpu_count=True), dict(hours=Decimal("NaN")),
                        dict(max_compute_usd=Decimal("0")), dict(gpu_type=" H100")):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                screen([], **changes)
        result = screen([node(1), node(2, price_per_gpu=Decimal("2"))])
        self.assertEqual([r["executor_id"] for r in result["candidates"]], [node(2)["id"], node(1)["id"]])

    def test_cli_exit_codes_and_no_raw_inventory_in_output(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "inventory.json"
            args = [sys.executable, "-m", "tools.miner_training.lium", str(path), "--gpu-type", "H100",
                    "--gpu-count", "2", "--max-usd-per-gpu-hour", "3", "--hours", "2", "--max-compute-usd", "12"]
            row = dict(node(), price_per_gpu=2.5, ip="private-example")
            path.write_text(json.dumps([row]), encoding="utf-8")
            result = subprocess.run(args, capture_output=True, text=True, check=False)
            self.assertEqual(result.returncode, 0)
            self.assertTrue(json.loads(result.stdout)["ok"])
            self.assertNotIn("private-example", result.stdout)
            row.update(active=None, is_responsive=None)
            row["specs"] = dict(row["specs"], tdx_attestation_passed=False)
            path.write_text(json.dumps([row]), encoding="utf-8")
            self.assertEqual(subprocess.run(args, capture_output=True, check=False).returncode, 0)
            self.assertEqual(subprocess.run(args + ["--confidential"], capture_output=True, check=False).returncode, 1)
            path.write_text("[]", encoding="utf-8")
            result = subprocess.run(args, capture_output=True, text=True, check=False)
            self.assertEqual(result.returncode, 1)
            path.write_text("{}", encoding="utf-8")
            result = subprocess.run(args, capture_output=True, text=True, check=False)
            self.assertEqual(result.returncode, 2)
            self.assertFalse(json.loads(result.stdout)["ok"])

    def test_standard_public_candidates_allow_unknown_liveness_and_no_cvm(self):
        specs = dict(node()["specs"], tdx_attestation_passed=False)
        row = node(active=None, is_responsive=None, specs=specs)
        result = screen([row])
        self.assertEqual(len(result["candidates"]), 1)
        self.assertFalse(result["candidates"][0]["listed_cvm"])
        self.assertEqual(result["use_scope"], "public_synthetic_development_only")
        self.assertEqual(screen([row], confidential=True)["candidates"], [])

    def test_standard_still_rejects_offline_partial_spot_pending_and_price_changes(self):
        rows = [node(1, active=False), node(2, is_responsive=False), node(3, active="true"),
                node(4, is_whole_host_free=False), node(5, available_gpu_count=1),
                node(6, has_no_pending_rental=False), node(7, spot_offer_only=True),
                node(8, tier="spot"), node(9, pending_price_per_hour=99),
                node(10, removal_at="future"), node(11, scheduled_notice={})]
        self.assertEqual(screen(rows)["candidates"], [])

    def test_confidential_requires_positive_responsiveness_and_cvm(self):
        specs = dict(node()["specs"], tdx_attestation_passed=False)
        rows = [node(1, active=None, is_responsive=None), node(2, specs=specs), node(3)]
        result = screen(rows, confidential=True)
        self.assertEqual([r["executor_id"] for r in result["candidates"]], [rows[2]["id"]])
        self.assertEqual(result["use_scope"], "confidential_candidate_requires_custody_verification")


if __name__ == "__main__":
    unittest.main()
