"""Prefilter an operator-supplied Lium GET /api/executors JSON array.

Usage: python3 -m tools.miner_training.lium inventory.json --gpu-type 'NVIDIA H100 80GB HBM3' \
    --gpu-count 1 --max-usd-per-gpu-hour 2.5 --hours 1 --max-compute-usd 2.5

This reads a local file only. Listings can be stale. A match is a candidate
for independent review, never a reservation, attestation, or spending authority.
The default is for public synthetic development only. Use --confidential to
require a positive CVM listing as well; protected work still needs independent
custody verification. The estimate covers GPU compute only at the regular listed rate.
"""

import argparse
import json
import sys
from collections import Counter
from decimal import Decimal, InvalidOperation
from pathlib import Path
from uuid import UUID


def _object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON key")
        result[key] = value
    return result


def _invalid_number(_):
    raise ValueError("non-finite JSON number")


def read_inventory(path):
    """Read the raw API array without accepting duplicate keys or NaN."""
    return json.loads(Path(path).read_text(encoding="utf-8"), parse_float=Decimal,
                      parse_constant=_invalid_number, object_pairs_hook=_object)


def _money(value):
    if type(value) not in (int, Decimal):
        return None
    value = Decimal(value)
    return value if value.is_finite() and value > 0 else None


def _id(row):
    if not isinstance(row, dict) or not isinstance(row.get("id"), str):
        return None
    try:
        parsed = str(UUID(row["id"]))
        return parsed if parsed == row["id"].lower() else None
    except ValueError:
        return None


def prefilter(rows, *, gpu_type, gpu_count, max_usd_per_gpu_hour, hours, max_compute_usd,
              confidential=False):
    """Return candidates and rejection counts from one untrusted snapshot.

    Require explicit whole-host availability and non-spot signals. Null liveness
    fields are common in public listings; an explicit offline signal rejects
    the host. The confidential mode additionally requires positive responsiveness
    and a CVM label. An operator must independently verify the actual allocation
    and any required custody before use.
    """
    if type(confidential) is not bool:
        raise ValueError("invalid confidentiality mode")
    if not isinstance(gpu_type, str) or not gpu_type.strip() or gpu_type != gpu_type.strip():
        raise ValueError("invalid exact GPU type")
    if type(gpu_count) is not int or gpu_count < 1:
        raise ValueError("invalid GPU count")
    rate_cap, duration, total_cap = map(_money, (max_usd_per_gpu_hour, hours, max_compute_usd))
    if None in (rate_cap, duration, total_cap):
        raise ValueError("price ceilings and hours must be positive finite decimals")
    if type(rows) is not list:
        raise ValueError("inventory must be the /api/executors JSON array")
    ids = [_id(row) for row in rows]
    valid_ids = [item for item in ids if item is not None]
    if len(set(valid_ids)) != len(valid_ids):
        raise ValueError("duplicate executor ID in inventory")

    rejected, candidates = Counter(), []
    cvm_listed = sum(isinstance(row, dict) and isinstance(row.get("specs"), dict)
                     and row["specs"].get("tdx_attestation_passed") is True for row in rows)
    for row, executor_id in zip(rows, ids):
        specs = row.get("specs") if isinstance(row, dict) else None
        reason = None
        if executor_id is None:
            reason = "invalid_executor_id"
        elif row.get("gpu_class") != gpu_type:
            reason = "gpu_type_mismatch"
        elif type(row.get("gpu_count")) is not int or row["gpu_count"] != gpu_count:
            reason = "gpu_count_mismatch"
        elif not isinstance(specs, dict) or not isinstance(specs.get("gpu"), dict) or (
                type(specs["gpu"].get("count")) is not int or specs["gpu"]["count"] != gpu_count):
            reason = "gpu_spec_count_unknown_or_mismatch"
        elif (row.get("is_whole_host_free") is not True or type(row.get("available_gpu_count")) is not int
              or row["available_gpu_count"] != gpu_count):
            reason = "whole_machine_availability_unknown_or_insufficient"
        elif row.get("has_no_pending_rental") is not True:
            reason = "pending_rental_or_unknown"
        elif row.get("spot_offer_only") is not False or specs.get("is_spot") is not False or row.get("tier") != "secure":
            reason = "non_spot_status_unknown_or_false"
        elif ("active" not in row or "is_responsive" not in row
              or (row["active"] is not None and row["active"] is not True)
              or (row["is_responsive"] is not None and row["is_responsive"] is not True)
              or row.get("is_slow_machine") is True):
            reason = "offline_or_invalid_liveness"
        elif confidential and row.get("is_responsive") is not True:
            reason = "responsiveness_unknown_or_false"
        elif confidential and specs.get("tdx_attestation_passed") is not True:
            reason = "cvm_label_missing_or_false"
        elif row.get("scheduled_notice") is not None or row.get("removal_at") is not None:
            reason = "scheduled_removal_or_notice"
        elif row.get("pending_price_per_hour") is not None or row.get("price_change_effective_date") is not None:
            reason = "pending_price_change"
        else:
            per_gpu = _money(row.get("price_per_gpu"))
            if per_gpu is None:
                reason = "price_missing_or_invalid"
            elif per_gpu > rate_cap or per_gpu * gpu_count * duration > total_cap:
                reason = "price_above_ceiling"
            else:
                per_hour = per_gpu * gpu_count
                estimate = per_hour * duration
                candidates.append(dict(executor_id=executor_id, gpu_type=gpu_type, gpu_count=gpu_count,
                                       listed_cvm=specs.get("tdx_attestation_passed") is True,
                                       usd_per_gpu_hour=str(per_gpu),
                                       usd_per_hour=str(per_hour), estimated_compute_usd=str(estimate)))
        if reason:
            rejected[reason] += 1
    candidates.sort(key=lambda row: (Decimal(row["estimated_compute_usd"]), row["executor_id"]))
    return dict(ok=True, total_listed=len(rows), cvm_listed=cvm_listed, candidates=candidates,
                rejected=dict(sorted(rejected.items())),
                use_scope=("confidential_candidate_requires_custody_verification" if confidential
                           else "public_synthetic_development_only"),
                authorization=False, limits="snapshot only; GPU compute estimate excludes other charges")


def _decimal_arg(value):
    try:
        number = Decimal(value)
    except InvalidOperation as exc:
        raise argparse.ArgumentTypeError("expected a positive decimal") from exc
    if not number.is_finite() or number <= 0:
        raise argparse.ArgumentTypeError("expected a positive finite decimal")
    return number


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("inventory", type=Path)
    parser.add_argument("--gpu-type", required=True, help="exact gpu_class from the API")
    parser.add_argument("--gpu-count", type=int, required=True)
    parser.add_argument("--max-usd-per-gpu-hour", type=_decimal_arg, required=True)
    parser.add_argument("--hours", type=_decimal_arg, required=True)
    parser.add_argument("--max-compute-usd", type=_decimal_arg, required=True)
    parser.add_argument("--confidential", action="store_true",
                        help="require responsive CVM listings; independent custody checks still apply")
    args = parser.parse_args(argv)
    try:
        result = prefilter(read_inventory(args.inventory), gpu_type=args.gpu_type, gpu_count=args.gpu_count,
                           max_usd_per_gpu_hour=args.max_usd_per_gpu_hour, hours=args.hours,
                           max_compute_usd=args.max_compute_usd, confidential=args.confidential)
    except (OSError, UnicodeError, ValueError, ArithmeticError):
        # Avoid copying potentially sensitive inventory contents into diagnostics.
        print(json.dumps(dict(ok=False, error="invalid inventory or constraints")))
        return 2
    print(json.dumps(result, sort_keys=True))
    return 0 if result["candidates"] else 1


if __name__ == "__main__":
    sys.exit(main())
