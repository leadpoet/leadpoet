"""Independent blind review of contender and control outputs in an offline confirmation.

Every distinct Chat and Auto outcome is covered, even identical passes.
A match cannot prove human participation, independence or generalization.
"""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryFile

from . import custody, draw, receipts, sponsor
from .adapter import read_regular_file
from .benchmark import private_output, write
from .intake import _json
from .screen import BASE, canonical, digest, fields, require


def check_blind(plan, packet):
    """Hold direct self-identification. A human must still check indirect cues."""
    markers = [BASE.split("@")[0], plan["parent"]]
    for entry in plan["entries"]:
        markers.extend((entry["adapter"], entry["hotkey"]))
    visible = draw.folded_draft(json.dumps(packet, ensure_ascii=False))
    require(not any(marker.casefold() in visible for marker in markers), "unblinded audit packet")


def collect(state, body, folder, trust, *, emit=None):
    """Rebuild all blind packets from the exact archives that passed full replay."""
    proof, plan = body["proof"], state["plan"]
    scope = canonical([receipts.AUDIT_HASH, body["previous"], proof])
    if not body["claims"]:
        return scope, {}
    expected = {}
    for repeat in sponsor.REPEATS:
        manifest = receipts.signed(folder, f"run-{repeat}.json", receipts.RUN_HASH, custody.PROOF_HASH, trust)
        require(manifest[receipts.RUN_HASH] == proof["captures"][repeat], "changed audit capture")
        for _, item in receipts._archive_lines(folder / f"run-{repeat}.jsonl", manifest["archive"]):
            case = item["case"]
            if plan["cases"][case]["lane"] == "decision":
                continue
            exchange = _json(item["raw"])
            request = exchange["request"]
            history, steps = receipts.observations(exchange, item, manifest)
            packet = dict(lane=request["lane"], inputs=request["inputs"], response=exchange["response"],
                          history=history, steps=steps)
            token = canonical([scope, packet])
            if token not in expected:
                check_blind(plan, packet)
                if emit is not None:
                    emit(token, packet)
            require(expected.setdefault(token, item["result"]) == item["result"], "conflicting audit grades")
    require(expected, "missing paired audit cases")
    return scope, expected


def export(state, body, folder, trust, destination):
    """Keep text off the heap and hide capture order, even for a full panel."""
    offsets = {}
    with TemporaryFile(dir=folder) as spool:
        def save(token, packet):
            offsets[token] = spool.tell()
            row = dict(packet=token, work=packet)
            spool.write((json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n").encode())

        scope, expected = collect(state, body, folder, trust, emit=save)
        summary = dict(scope=scope, count=len(expected), inventory=canonical(sorted(expected)))
        checksum = sha256()
        with private_output(destination) as stream:
            header = json.dumps(summary, sort_keys=True) + "\n"
            checksum.update(header.encode())
            stream.write(header)
            for token in sorted(expected):
                spool.seek(offsets[token])
                raw = spool.readline()
                checksum.update(raw)
                stream.write(raw.decode())
    return checksum.hexdigest()


def marks(directory, archive, packets):
    calls = set()
    votes, cost = receipts._rating_archive(directory, archive, packets, calls, charges=set(), ceiling=0)
    require(not calls and not cost, "independent audit cannot dispatch paid calls")
    return votes


def prepare(queue, pin, ratings):
    """Auditor host. Check the pinned export and completed ratings without the answer key."""
    header, packets = None, []
    for _, row in receipts._archive_lines(queue, digest(pin)):
        if header is None:
            fields(row, "scope count inventory")
            digest(row["scope"])
            header = row
            continue
        fields(row, "packet work")
        fields(row["work"], "lane inputs response history steps")
        token = canonical([header["scope"], row["work"]])
        require(token == row["packet"] and (not packets or packets[-1] < token), "invalid audit packet")
        packets.append(token)
    require(header and packets and type(header["count"]) is int and header["count"] == len(packets)
            and header["inventory"] == canonical(packets), "incomplete audit inventory")
    archive = digest(ratings.name)
    marks(ratings.parent, archive, set(packets))
    return sponsor.unsigned(dict(scope=header["scope"], inventory=header["inventory"], archive=archive),
                            receipts.AUDIT_HASH)


def verify(folder, trust, scope, expected):
    """Authenticate the independent return before the reviewer may sign a win."""
    name = receipts.AUDIT_HASH
    report = receipts.signed(folder, "audit.json", name, name, trust)
    fields(report, "scope inventory archive " + name + " signature")
    require(report["scope"] == scope and report["inventory"] == canonical(sorted(expected)), "wrong audit inventory")
    votes = marks(folder / "evidence", report["archive"], expected.keys())
    return report[name], votes == expected


def main(argv=None):
    cli = argparse.ArgumentParser(description=prepare.__doc__)
    cli.add_argument("queue", type=Path)
    cli.add_argument("ratings", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("--queue-sha256", required=True)
    args = cli.parse_args(argv)
    report = prepare(args.queue, args.queue_sha256, args.ratings)
    write(args.out, report)
    print(json.dumps({"stage": "unsigned", "digest": report[receipts.AUDIT_HASH]}))


if __name__ == "__main__":
    main()
