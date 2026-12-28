"""Offline assembly from retained, ungraded validator exchanges. No signing or dispatch."""

from functools import partial
from hashlib import sha256
import json
import re

from . import access, audit, champion, confirmation, draw, funding, receipts, sponsor
from .adapter import read_regular_file
from .benchmark import private_output
from .intake import _json
from .screen import canonical, digest, fields, require


def _encode(value):
    return json.dumps(value, allow_nan=False, separators=(",", ":"))


def _line(row):
    data = (_encode(row) + "\n").encode()
    require(len(data) <= receipts.LINE_LIMIT, "oversized exchange")
    return data


def original(raw):
    """Index one already archived exchange without rewriting its original JSON text."""
    require(type(raw) is str, "expected original JSON text")
    exchange = _json(raw)
    fields(exchange, "request response trace")
    case = canonical(draw.workflow_case(exchange["request"]))
    trace = exchange["trace"]
    require(type(trace) is dict and "overhead_micros" not in trace and "result" not in trace,
            "expected ungraded trace")
    meter = trace.get("meter")
    fields(meter, "arm model attempt input_tokens tokens wall_ms")
    return _line(dict(case=case, raw=raw, **meter))


def _attach(raw, overhead):
    """Insert one field. Do not normalize whitespace, escapes or recorded numbers."""
    # The complete top-level object and nonempty trace have already been checked.
    decoder = json.JSONDecoder()
    start = raw.index("{") + 1
    while True:
        key, end = decoder.raw_decode(raw, raw.index('"', start))
        start = re.compile(r"\s*:\s*").match(raw, end).end()
        if key == "trace":
            return raw[:start + 1] + f'"overhead_micros":{overhead},' + raw[start + 1:]
        _, start = decoder.raw_decode(raw, start)


def finish(line, result, overhead_micros):
    """Create a distinct unsigned line. Only the result and common overhead are added."""
    item = _json(line)
    require(original(item["raw"]) == line, "changed ungraded line")
    require(result in ("pass", "miss", "unsafe"), "missing final result")
    raw = _attach(item["raw"], funding.amount(overhead_micros))
    return _line(dict(item, raw=raw, result=result))


def _registered(trust, reservation):
    with champion.ledger(trust) as (db, live):
        state = champion.launch_scope(live, reservation)
        record = champion._launch_record(db, trust, reservation)
        require(record is not None and record["certificate"]["head"] == canonical(state),
                "missing or changed registered launch")
        return state, record["launch"], live["plan"]


def _inputs(trust, folder):
    reserve = receipts.reservation(folder, trust)
    require(reserve["workload"] == "workflows", "full workflow reservation required")
    state, launch, roster = _registered(trust, reserve[receipts.RESERVE_HASH])
    access.verify_launch(launch, state["assignment"], registered=True)
    receipts.worker_evidence(folder, reserve, launch, state["baseline"]["hardware"])
    source = folder / "original"
    receipts._capture_files(source, complete=True)
    captures = []
    previous = reserve["issued"]
    for repeat in sponsor.REPEATS:
        run = receipts._capture_manifest(source, trust, repeat, canonical(state), reserve, launch,
                                         previous, reserve["expires"])
        captures.append(run)
        previous = run["finished"]
    refs = [digest(run[k]) for run in captures for k in ("archive", "session")]
    require(len(set(refs)) == len(refs), "reused evidence")
    return state, launch, roster, reserve, captures


def _prepare(trust, folder, scratch, *, destination=None, evidence=None, overhead=None):
    state, launch, roster, reserve, runs = _inputs(trust, folder)
    scope = canonical(["glimmer-private-readings-v1", state, launch, runs])
    plan, models = state["plan"], receipts._capture_models(state, reserve)
    packets, grades, seen = {}, {}, set()
    share = None
    if destination is None:
        receipts._check_overhead(reserve, funding.amount(overhead))
        share = overhead // receipts.coverage(reserve)["attempts"]

    def inventory(save):
        keys, previous = {}, 0
        for run in runs:
            slots = receipts._slots(plan["cases"], run["repeat"])
            path = folder / "original" / f'run-{run["repeat"]}.jsonl'
            for line, row in receipts._archive_lines(path, run["archive"]):
                require(original(row["raw"]) == line, "changed ungraded line")
                case, arm = row["case"], row["arm"]
                require(next(slots, None) == (case, arm) and row["model"] == models[arm],
                        "unexpected original slot")
                exchange, metadata, cost = receipts._observation(row, plan["cases"], state["baseline"]["settings"], seen)
                receipts._check_job_cost(cost, reserve)
                if share is not None:
                    receipts._ranked_cost(dict(cost_micros=cost), share)
                confirmation.check_usage({case: {arm: row}}, reserve["limits"])
                history, steps = receipts._ungraded(exchange, row, run)
                previous = receipts._serial_time(exchange["trace"], previous)

                def send(key, response, history, steps):
                    packet = dict(lane=metadata["lane"], inputs=exchange["request"]["inputs"],
                                  response=response, history=history, steps=steps)
                    audit.check_blind(roster, packet)
                    save(key, packet)

                key = receipts._reading_packet(case, exchange, metadata, history, steps, keys, emit=send)
                packets[row["attempt"]] = key
                if metadata["lane"] == "decision":
                    request = exchange["request"]
                    chosen = [request["inputs"]["choices"].get(step.strip()) for step in steps]
                    grade = receipts._decision_result(request, exchange["response"], history, chosen)
                    require(grades.setdefault(key, grade) == grade, "conflicting decisions")
            require(next(slots, None) is None, "incomplete original run")
        require(any(keys.values()), "missing blind reader controls")
        if destination is None:
            report = dict(head=canonical(state), evidence=digest(evidence))
            checks, outcomes = receipts._resolve_readers(
                folder / "evidence", report, state["baseline"]["readers"], trust,
                keys, set(packets.values()), seen, overhead, reserve["budget"])
            require(checks.calibrated, "failed blind reader control")
            grades.update(outcomes)
        require(_registered(trust, state["reservation"]) == (state, launch, roster), "changed launch")
        return scope, keys

    pin = audit.export_packets(scratch, destination, inventory)
    index = dict(scope=scope, queue=pin, attempts=len(packets), bindings=canonical(packets))
    return index, state, models, packets, grades, runs, seen


def prepare(trust, folder, destination):
    """Export only blind work. Keep the attempt-to-packet index off the reader host."""
    review, *_ = _prepare(trust, folder, destination.parent, destination=destination)
    return review


def _assemble(scope, folder, trust, launch, cohort_grades, drafts, *, staging):
    review = _json(read_regular_file(folder / "readings-index.json"))
    expenses = _json(read_regular_file(folder / "expenses.json"))
    fields(expenses, "evidence overhead_micros")
    overhead = expenses["overhead_micros"]
    expected, state, models, packets, grades, runs, original_refs = _prepare(
        trust, folder, staging, evidence=expenses["evidence"], overhead=overhead)
    require(state == scope and runs[0]["launch"] == canonical(launch), "changed recording scope")
    require(review == expected, "changed review inventory")
    require(grades.keys() == set(packets.values()), "wrong grade inventory")
    receipts._check_cohort(cohort_grades, grades)
    destination = staging / state["finalist"]
    destination.mkdir(mode=0o700, exist_ok=False)
    requests, seen, verified, accounting = [], set(), {}, {}
    for run in runs:
        path = destination / f'run-{run["repeat"]}.jsonl'
        h = sha256()
        with private_output(path) as stream:
            source = folder / "original" / path.name
            for line, item in receipts._archive_lines(source, run["archive"]):
                completed = finish(line, grades[packets[item["attempt"]]], overhead)
                stream.write(completed.decode())
                h.update(completed)
        body = {k: v for k, v in run.items() if k not in ("signature", receipts.RUN_HASH)}
        body["archive"] = h.hexdigest()
        receipts.attempts(path, body, models, None, seen, verified,
                          state["plan"]["cases"], accounting, settings=state["baseline"]["settings"],
                          passed_drafts=drafts)
        requests.append(sponsor.unsigned(body, receipts.RUN_HASH))
    require(grades == verified, "grade mismatch")
    request = dict(head=canonical(state), grades=canonical(verified), evidence=expenses["evidence"])
    grade = sponsor.unsigned(request, receipts.GRADES_HASH)
    summary = dict(adapter=state["finalist"], run_requests=requests, grade_request=grade)
    first, last = runs
    window = (first["device"], first["started"], last["finished"])
    refs = [run[k] for run in runs for k in ("archive", "session")]
    refs.extend(doc["archive"] for doc in requests)
    return summary, window, [*refs, *original_refs, canonical(grade[receipts.GRADES_HASH])]


def assemble(trust, directory, staging):
    """Return signing requests only after every entrant has passed shared replay checks."""
    staging.mkdir(mode=0o700, exist_ok=False)
    checks, _ = champion.inspect_workflows(trust, directory, partial(_assemble, staging=staging), complete=True)
    return dict(entries=checks)
