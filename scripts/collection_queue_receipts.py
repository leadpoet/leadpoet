"""Prepare and check private queue receipts offline. Never authorize or enqueue work."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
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


def review(paths):
    """Read original bytes without re-encoding them or disclosing slot identities."""
    from scripts.collection_review import read_file

    seen, scopes = set(), []
    for path in paths:
        raw = read_file(path, maximum=MAX_BYTES)
        document = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique, parse_constant=_reject_constant)
        scopes.append(_summary(document, raw, seen))
    return {"scopes": scopes, "slot_count": len(seen),
            "max_spend_microusd": sum(s["max_spend_microusd"] for s in scopes)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipts", type=Path, nargs="+", help="private receipts intended to run together")
    args = parser.parse_args(argv)
    try:
        result = review(args.receipts)
    except (OSError, ValueError, RecursionError):
        parser.error("Check private file permissions, receipt structure and overlapping draws.")
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
