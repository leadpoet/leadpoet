"""Check private queue receipts offline or read their progress. Never authorize or enqueue work."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
import tempfile

# The native wire contract is owned by migrations 844 and 875.
FIELDS = ("batch_id", "slot", "scenario_id", "model", "repeat", "original_cap_microusd")
MAX_BYTES = 2 << 20
MAX_BIGINT = (1 << 63) - 1


def _summary(document, raw, seen):
    """Bind the review figures to exact bytes and reject overlapping draws."""
    if (len(raw) > MAX_BYTES or not isinstance(document, dict)
            or not isinstance(document.get("scope"), (str, dict)) or not document["scope"]
            or document.get("slot_fields") != list(FIELDS)):
        raise ValueError("invalid queue receipt")
    rows = document.get("slots")
    if not isinstance(rows, list) or not 0 < len(rows) <= 4096:
        raise ValueError("invalid slot count")
    total = 0
    for row in rows:
        if not isinstance(row, list) or len(row) != len(FIELDS):
            raise ValueError("invalid draw")
        batch, slot, scenario, model, repeat, cap = row
        if (not all(isinstance(v, str) and v and "\x00" not in v for v in (batch, scenario, model))
                or type(slot) is not int or not 0 <= slot < 4096
                or type(repeat) is not int or not 0 <= repeat <= MAX_BIGINT
                or type(cap) is not int or not 0 < cap <= MAX_BIGINT - total):
            raise ValueError("invalid draw identity or cap")
        if (batch, slot) in seen:
            raise ValueError("overlapping queue draws")
        seen.add((batch, slot))
        total += cap
    return {"scope_sha256": sha256(raw).hexdigest(), "slot_count": len(rows), "max_spend_microusd": total}


def _publish(path, raw):
    """Publish complete owner-only bytes once, including under concurrent planners."""
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent) as tmp:
        tmp.write(raw)
        tmp.flush()
        os.fsync(tmp.fileno())
        try:
            os.link(tmp.name, path)
        except FileExistsError as exc:
            raise ValueError("refusing to overwrite an existing receipt") from exc
        tmp.seek(0)
        if tmp.read() != raw or not os.path.samestat(os.fstat(tmp.fileno()), path.lstat()):
            raise ValueError("written receipt bytes differ from the reviewed identity")


def prepare(scope, slots, path=None):
    """Keep the original JSON spelling, order and final newline of frozen rosters."""
    document = {"scope": scope, "slot_fields": list(FIELDS), "slots": slots}
    raw = (json.dumps(document, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    summary = _summary(document, raw, set())
    if path is not None:
        _publish(Path(path), raw)
    return document, summary


def experiment_summary(spec, scope, selection, cap, path):
    """Number slots before selecting, so a remainder keeps its frozen coordinates."""
    rows = []
    for i in range(*selection.indices(len(spec.slots))):
        case, arm, repeat = spec.slots[i]
        rows.append([spec.batch_id, i, case["scenario_id"], arm["model"], repeat, cap])
    _, summary = prepare(scope, rows, path)
    return {"selected_slots": summary["slot_count"], "selected_cap_microusd": summary["max_spend_microusd"],
            "scope_sha256": summary["scope_sha256"]}


def _unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("ambiguous receipt")
    return obj


def _reject_constant(value):
    raise ValueError("non-finite number in receipt")


def review(paths, *, progress=None):
    """Read original bytes without re-encoding them or disclosing slot identities."""
    from scripts.collection_review import read_file

    seen, scopes, slots = set(), [], []
    for path in paths:
        raw = read_file(path, maximum=MAX_BYTES)
        document = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique, parse_constant=_reject_constant)
        scope = _summary(document, raw, seen)
        scopes.append(scope)
        if progress is not None:
            if len(seen) > 4096:
                raise ValueError("too many draws for live inspection")
            slots.extend(dict(digest=scope["scope_sha256"], n=scope["slot_count"], cap=scope["max_spend_microusd"],
                              batch=row[0], slot=row[1], model=row[3]) for row in document["slots"])
    result = {"scopes": scopes, "slot_count": len(seen),
              "max_spend_microusd": sum(s["max_spend_microusd"] for s in scopes)}
    if progress is not None:
        from scripts.collection_window_progress import observe
        result["progress"] = observe(scopes, slots, *progress)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipts", type=Path, nargs="+", help="private receipts intended to run together")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--progress", action="store_true", help="operator-only read of existing assignments")
    mode.add_argument("--rehearse-delivery", action="store_true",
                      help="exercise the excluded Glimmer packets in one new private directory")
    mode.add_argument("--verify-delivery", metavar="MANIFEST_SHA256",
                      help="recheck an offline rehearsal against the original manifest pin")
    parser.add_argument("--local-port", type=int)
    parser.add_argument("--ca-file", type=Path)
    args = parser.parse_args(argv)
    if args.progress:
        if not args.local_port or not args.ca_file:
            parser.error("Live progress needs the operator tunnel port and CA file.")
    elif args.local_port is not None or args.ca_file is not None:
        parser.error("Connection settings require --progress.")
    try:
        if args.rehearse_delivery or args.verify_delivery is not None:
            from scripts import collection_delivery
            if len(args.receipts) != 1:
                parser.error("An offline delivery rehearsal uses exactly one directory.")
            root = args.receipts[0]
            if args.rehearse_delivery:
                def opened(pin):
                    print("Offline delivery manifest SHA-256", pin, file=sys.stderr, flush=True)
                result = collection_delivery.rehearse(root, opened=opened)
            else:
                result = collection_delivery.review(root, args.verify_delivery)
        else:
            result = review(args.receipts, progress=(args.local_port, args.ca_file) if args.progress else None)
    except (OSError, ValueError, RecursionError, KeyError, TypeError):
        if args.rehearse_delivery or args.verify_delivery is not None:
            parser.error("Check the private delivery directory, original manifest pin and signed records.")
        parser.error("Check private file permissions, receipt structure and overlapping draws.")
    except Exception as exc:
        # Database errors can contain query parameters. Never disclose them.
        parser.exit(1, f"Progress unavailable ({type(exc).__name__}). Do not resubmit.\n")
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
