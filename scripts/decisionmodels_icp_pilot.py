"""Compare REAX 1.3 on the frozen synthetic ICP study, using an operator's own key."""
import argparse
from collections import Counter
from decimal import Decimal, InvalidOperation
from hashlib import sha256
from http.client import HTTPException, HTTPSConnection
import json
import math
import os
from pathlib import Path
from time import monotonic

from lead_order_vault import icp_fit


HOST = "api.decisionmodels.io"
MODEL = "reax-1.3"
MAX_TOKENS = 28_672
NANOS_PER_TOKEN = 400  # USD or EUR 0.40 per million billed input tokens
PER_CALL_NANOS = MAX_TOKENS * NANOS_PER_TOKEN
NANOS = 1_000_000_000
MAX_RESPONSE_BYTES = 2_000_000


def exchange(method, path, headers, body=None):
    # Direct HTTPS to the same vendor host. Redirects are returned as errors.
    conn = HTTPSConnection(HOST, timeout=45)
    try:
        conn.request(method, path, body=body, headers=headers)
        resp = conn.getresponse()
        raw = resp.read(MAX_RESPONSE_BYTES + 1)
        if len(raw) > MAX_RESPONSE_BYTES:
            raise ValueError("Provider response exceeds size limit")
        return resp.status, {k.lower(): v for k, v in resp.getheaders()}, raw
    finally:
        conn.close()


def check_tariff(send):
    status, _, data = send("GET", "/v1/models", {})
    if status != 200:
        raise ValueError("Could not check the public tariff")
    models = [m for m in json.loads(data)["data"] if m["id"] == MODEL]
    if len(models) != 1:
        raise ValueError("Pinned REAX model missing from public catalog")
    model = models[0]
    p = model["prices"]
    if not (model["kind"] == "pinned" and model["status"] == "available"
            and model["tier_availability"]["eu"] is True
            and type(model["max_input_tokens"]) is int and 0 < model["max_input_tokens"] <= MAX_TOKENS
            and p["unit"] == "per_million_input_tokens" and p["output_tokens"] == "free"
            and all(0 <= Decimal(str(p[c]["eu"])) <= Decimal("0.4") for c in ("USD", "EUR"))):
        raise ValueError("Catalog changed outside the reviewed EU model or price bounds")
    return p["price_version"]


def read_charge(headers):
    amount = headers.get("s1-charge-nanos", "")
    currency = headers.get("s1-currency")
    if not (currency in ("USD", "EUR") and amount.isascii() and amount.isdecimal()
            and len(amount) <= 18):
        return None
    return {"currency": currency, "nanos": int(amount)}


def valid_probability(value):
    return type(value) in (int, float) and 0 <= value <= 1


def read_decision(raw, headers):
    doc = json.loads(raw)
    version = doc.get("model_version")
    rid = doc.get("id")
    if not (doc.get("model") == MODEL and doc.get("tier") == "eu"
            and isinstance(version, str) and version.strip() and isinstance(rid, str) and rid.strip()
            and not doc.get("model_fallback") and not headers.get("s1-model-fallback")
            and headers.get("s1-model-version", version) == version
            and headers.get("s1-region", "eu") == "eu" and headers.get("s1-model", MODEL) == MODEL
            and headers.get("s1-request-id", rid) == rid):
        raise ValueError("Unverified model, version, tier or request identity")
    usage = doc["usage"]
    if not (type(usage["input_tokens"]) is int and 1 <= usage["input_tokens"] <= MAX_TOKENS
            and type(usage["output_tokens"]) is int and usage["output_tokens"] >= 0
            and type(usage["decisions"]) is int and usage["decisions"] == 1):
        raise ValueError("Invalid usage for a single decision")
    action = doc["answers"]["action"]
    probs = action["probabilities"]
    if not (action["type"] == "choice" and action["choice"] in icp_fit.CHOICES
            and valid_probability(action["confidence"]) and set(probs) == set(icp_fit.CHOICES)
            and all(valid_probability(x) for x in probs.values())
            and math.isclose(sum(probs.values()), 1, abs_tol=0.001)):
        raise ValueError("Invalid action or probability distribution")
    return {"action": action["choice"], "confidence": action["confidence"], "probabilities": probs,
            "input_tokens": usage["input_tokens"], "model_version": version, "request_id": rid}


def run(*, full=False, live=False, output=None, max_cost=Decimal("0.03"), key=None, send=exchange):
    bank = icp_fit.cases()
    case_ids = list(bank) if full else list(bank)[:2]
    max_nanos = len(case_ids) * PER_CALL_NANOS
    plan = {"model": MODEL, "region": "eu", "cases": len(case_ids),
            "max_native_cost": str(Decimal(max_nanos) / NANOS), "account_currencies": ["USD", "EUR"]}
    if not live:
        return {"mode": "preview", **plan}
    if not key or output is None:
        raise ValueError("Live mode requires DECISIONMODELS_API_KEY and a new --output path")
    if not max_cost.is_finite() or max_cost <= 0 or Decimal(max_nanos) / NANOS > max_cost:
        raise ValueError("Selected cases exceed the specified --max-cost in account currency")
    price_version = check_tariff(send)
    # A journal belongs to one run. Never overwrite it or replay an interrupted attempt.
    with Path(output).open("x", encoding="utf-8") as journal:
        def record(row):
            journal.write(json.dumps(row, allow_nan=False) + "\n")
            journal.flush()
            os.fsync(journal.fileno())

        record({"event": "plan", "tariff": price_version, **plan})
        totals = Counter()
        completed = correct = false_submits = missed_submits = attempted = unknown_charges = 0
        positive_charge_calls = 0
        versions = set()
        for cid in case_ids:
            body = icp_fit.request(icp_fit.JEV, cid)
            del body["provider"]
            body["model"] = MODEL
            wire = icp_fit.encoded(body)
            digest = sha256(wire).hexdigest()
            expected = bank[cid][1]
            record({"event": "attempt", "case": cid, "request_sha256": digest})
            headers = {"Authorization": "Bearer " + key, "Content-Type": "application/json",
                       "S1-Region": "eu", "Idempotency-Key": digest}
            started = monotonic()
            attempted += 1
            charge = None
            status = None
            try:
                status, response_headers, raw = send("POST", "/v1/systemone", headers, wire)
                charge = read_charge(response_headers)
                if charge:
                    totals[charge["currency"]] += charge["nanos"]
                    positive_charge_calls += charge["nanos"] > 0
                if status != 200:
                    raise ValueError("Inference response unavailable")
                decision = read_decision(raw, response_headers)
            except (OSError, ValueError, KeyError, TypeError, AttributeError, ArithmeticError, HTTPException) as exc:
                # Provider bodies and exception messages can contain private diagnostic text.
                unknown_charges += charge is None
                record({"event": "incomplete", "case": cid, "http_status": status,
                        "error": type(exc).__name__, "charge": charge})
                break
            record({"event": "decision", "case": cid, "expected": expected, **decision,
                    "charge": charge, "elapsed_ms": round((monotonic() - started) * 1000)})
            versions.add(decision["model_version"])
            action = decision["action"]
            completed += 1
            correct += action == expected
            false_submits += action == "submit" and expected != "submit"
            missed_submits += action != "submit" and expected == "submit"
            if charge is None:
                unknown_charges += 1
            if charge is None or charge["nanos"] > PER_CALL_NANOS or len(versions) != 1 or len(totals) != 1:
                break

        result = {"selected": len(case_ids), "attempted": attempted, "completed": completed,
                  "correct": correct, "false_submits": false_submits, "missed_submits": missed_submits,
                  "reported_charge_nanos": dict(totals), "unknown_charges": unknown_charges,
                  "positive_charge_calls": positive_charge_calls,
                  "model_versions": sorted(versions)}
        result["verified"] = (completed == len(case_ids) and not unknown_charges and len(versions) == 1
                              and len(totals) == 1 and charge is not None and charge["nanos"] <= PER_CALL_NANOS)
        record({"event": "summary", **result})
        return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all", action="store_true", help="use all 48 cases instead of the first pair")
    parser.add_argument("--live", action="store_true", help="send paid requests using an operator-owned key")
    parser.add_argument("--output", type=Path, help="new path for the live JSONL journal")
    parser.add_argument("--max-cost", default="0.03", help="maximum total at the verified tariff in account currency")
    args = parser.parse_args(argv)
    try:
        result = run(full=args.all, live=args.live, output=args.output, max_cost=Decimal(args.max_cost),
                     key=os.environ.get("DECISIONMODELS_API_KEY"))
    except (ValueError, InvalidOperation, OSError, KeyError) as exc:
        parser.exit(2, f"{exc}\n")
    print(json.dumps(result))
    return 0 if result.get("verified", True) else 1


if __name__ == "__main__":
    raise SystemExit(main())
