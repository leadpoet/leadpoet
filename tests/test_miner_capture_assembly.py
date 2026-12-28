"""Rebuild the signed rehearsal from separately frozen ungraded records."""
from hashlib import sha256
import json
import shutil

import pytest

from lab_arena.signing import sign_document
from test_miner_champion import archive, cohort, contest, register_launch, screen_round  # noqa: F401
from test_miner_champion_records import _resign, _signed, abort, blind_evidence, captured_jobs, original, settle
from tools.miner_training import champion, exchanges, receipts, recording, sponsor
from tools.miner_training.screen import canonical, read


@pytest.fixture
def sample(contest, request):
    x = contest
    if getattr(request, "param", "discovery") == "confirmation":
        state = screen_round(x, "record", ["quality"])
        folder = x.root / str(state["round"])
    else:
        draw = champion.begin(x.trust, *cohort(x, "record"))
        state = champion.entrant(draw, 0)
        folder = x.root / "record" / state["finalist"]
    launch = register_launch(x, folder)
    archive(folder, state, x.recorder, x.billing, x.reviewer, gain="tokens", launch=launch, overhead=1)
    return folder, state, x.trust


def freeze(folder, recorder, repeat=1, **changes):
    fields = read(folder.parent / f"run-{repeat}.json")
    fields.pop("signature")
    fields.pop(receipts.RUN_HASH)
    fields["archive"] = sha256((folder / f"run-{repeat}.jsonl").read_bytes()).hexdigest()
    fields.update(changes)
    return _signed(folder / f"run-{repeat}.json", recorder, receipts.RUN_HASH, **fields)


@pytest.fixture
def recorded(sample, contest):
    return freeze_sample(sample, contest)


def freeze_sample(sample, contest):
    folder, state, trust = sample
    original = folder / "original"
    original.mkdir()
    for repeat in sponsor.REPEATS:
        signed = read(folder / f"run-{repeat}.json")
        with (original / f"run-{repeat}.jsonl").open("xb") as stream:
            for _, row in receipts._archive_lines(folder / f"run-{repeat}.jsonl", signed["archive"]):
                exchange = json.loads(row["raw"])
                del exchange["trace"]["overhead_micros"]
                raw = json.dumps(exchange, indent=1, ensure_ascii=False)
                line = recording.original(raw)
                assert json.loads(line)["raw"] == raw and "result" not in json.loads(line)
                stream.write(line)
        freeze(original, contest.recorder, repeat)
    return original, contest.recorder, dict(overhead_micros=1, evidence=read(folder / "grades.json")["evidence"])


def check_abort(sample, launch):
    folder, state, trust = sample
    return receipts.checked_settlement(folder, trust, state["reservation"], state["assignment"],
                                       registered_launch=canonical(launch), cancelled=True, state=state)


@pytest.fixture
def ungraded(sample, recorded):
    folder, _, _ = sample
    # Keep only the pre-assembly originals, as if review had just started.
    launch = read(folder / "release.json")["launch"]
    for path in [*folder.glob("run-*"), folder / "grades.json"]:
        path.unlink()
    return recorded[0], launch


def test_cancellation_cannot_ignore_originals(sample, ungraded, contest):
    folder, state, _ = sample
    _, launch = ungraded
    abort(folder, state, contest.recorder, contest.billing, launch=launch, partial={})
    with pytest.raises(ValueError, match="unbound partial capture"):
        check_abort(sample, launch)
    abort(folder, state, contest.recorder, contest.billing, launch=launch)
    with pytest.raises(ValueError, match="prior work missing"):
        check_abort(sample, launch)


@pytest.mark.parametrize("copied", [False, True])
def test_cancellation_counts_signed_ungraded_work_once(sample, ungraded, contest, copied):
    folder, state, _ = sample
    source, launch = ungraded
    pins = {}
    for path in source.glob("*.jsonl"):
        pins[path.name] = sha256(path.read_bytes()).hexdigest()
        if copied:
            shutil.copyfile(path, folder / path.name)
    jobs = list(captured_jobs(source))
    abort(folder, state, contest.recorder, contest.billing, jobs=jobs, launch=launch)
    balance, refs = check_abort(sample, launch)
    assert balance["billed_micros"] == len(jobs) == 6 * len(state["plan"]["cases"])
    assert balance["billed_micros"] + balance["refunded_micros"] == balance["prepaid_micros"]
    assert set(pins.values()) <= set(refs.values())
    with (source / "run-1.jsonl").open("ab") as stream:
        stream.write(b" ")
    with pytest.raises(ValueError):
        check_abort(sample, launch)


def test_settlement_rejects_unrelated_originals(sample, recorded):
    folder, state, trust = sample
    source, recorder, _ = recorded
    # A separately signed archive for a different session cannot support this invoice.
    freeze(source, recorder, repeat=0, session=canonical("unrelated"))
    with pytest.raises(ValueError, match="changed original manifest"):
        receipts.reconstruct(state, folder, trust)


@pytest.mark.parametrize("fault", ["unsigned", "missing", "omitted", "altered", "unfinished", "intact"])
def test_cancel_after_review_binds_original_expenses(sample, recorded, ungraded, contest, fault):
    folder, state, _ = sample
    source, launch = ungraded
    expenses = recorded[2]
    (folder / "expenses.json").write_text(json.dumps(expenses))
    jobs = list(captured_jobs(source))
    kind = receipts.STOPPED_READS_HASH
    unfinished = [jobs[0]["attempt"]] if fault == "unfinished" else []
    report = sign_document(contest.reviewer, sponsor.unsigned(dict(
        head=canonical(state), evidence=expenses["evidence"], unfinished=unfinished), kind), hash_field=kind)
    ref = original(folder, json.dumps(report).encode())
    scope = {} if fault == "omitted" else {"reviews": ref}
    abort(folder, state, contest.recorder, contest.billing, launch=launch, jobs=jobs, overhead=1, **scope)
    if fault == "unsigned":
        (source / "run-1.json").unlink()
    if fault == "missing":
        source.rename(folder / "absent")
    if fault == "altered":
        (folder / "expenses.json").write_text(json.dumps(dict(expenses, evidence=canonical("other"))))
    if fault == "intact":
        balance, refs = check_abort(sample, launch)
        assert balance["billed_micros"] == len(jobs) + 1
        assert refs["reviews"] == canonical(report[kind])
    else:
        with pytest.raises(ValueError):
            check_abort(sample, launch)


@pytest.mark.parametrize("stage", ["first", "unsigned", "graded", "changed"])
def test_cancel_mid_assembly_keeps_both_restarts(sample, recorded, ungraded, contest, stage):
    folder, state, _ = sample
    source, launch = ungraded
    staging = folder / "staged"
    expenses = recorded[2]
    request, = assemble(sample, prepare(sample), expenses, staging)["entries"]
    for i, manifest in enumerate(request["run_requests"]):
        path = folder / f"run-{i}.jsonl"
        if i and stage == "first":
            break  # Only original/run-1.jsonl exists.
        shutil.copyfile(staging / state["finalist"] / path.name, path)
        if i and stage == "unsigned":
            break  # The second archive is assembled, awaiting its signature.
        signed = sign_document(contest.recorder, manifest, hash_field=receipts.RUN_HASH)
        path.with_suffix(".json").write_text(json.dumps(signed))
    scope = {}
    if stage in ("graded", "changed"):
        grade = sign_document(contest.reviewer, request["grade_request"], hash_field=receipts.GRADES_HASH)
        (folder / "grades.json").write_text(json.dumps(grade))
    else:
        kind = receipts.STOPPED_READS_HASH
        report = sign_document(contest.reviewer, sponsor.unsigned(dict(
            head=canonical(state), evidence=expenses["evidence"], unfinished=[]), kind), hash_field=kind)
        scope["reviews"] = original(folder, json.dumps(report).encode())
    jobs = list(captured_jobs(source))
    abort(folder, state, contest.recorder, contest.billing, jobs=jobs, launch=launch, overhead=1, **scope)
    if stage == "changed":
        # Even a newly signed, semantically equivalent exchange must preserve the original bytes.
        path = source / "run-1.jsonl"
        lines = path.read_bytes().splitlines(keepends=True)
        lines[0] = recording.original(json.loads(lines[0])["raw"] + " ")
        path.write_bytes(b"".join(lines))
        freeze(source, contest.recorder)
        with pytest.raises(ValueError, match="changed original exchange"):
            check_abort(sample, launch)
    else:
        balance, refs = check_abort(sample, launch)
        assert balance["billed_micros"] == len(jobs) + 1
        assert ("grades" in refs) == (stage == "graded")
        assert ("reviews" in refs) == (stage != "graded")


@pytest.mark.parametrize("torn", [False, True])
def test_cancel_during_original_recording(sample, ungraded, contest, torn):
    folder, state, _ = sample
    source, launch = ungraded
    path = source / "run-1.jsonl"
    (source / "run-1.json").unlink()
    first, second, *_ = path.read_bytes().splitlines(keepends=True)
    path.write_bytes(first)
    jobs = list(captured_jobs(source))
    if torn:
        path.write_bytes(first + second[:14])
    for attempted in (jobs[:-1], jobs):
        abort(folder, state, contest.recorder, contest.billing, jobs=attempted, launch=launch)
        if len(attempted) < len(jobs):
            with pytest.raises(ValueError, match="prior work missing"):
                check_abort(sample, launch)
        else:
            assert check_abort(sample, launch)[0]["billed_micros"] == len(jobs)


@pytest.mark.parametrize("field,reason", [
    ("model_input", "wrong model input"),
    ("settings", "wrong serving settings"),
    ("wall_ms", "invalid job wall time"),
    ("input_tokens", "model token totals disagree"),
    ("tokens", "model token totals disagree"),
])
def test_cancel_binds_the_meter_to_the_completed_exchange(sample, ungraded, contest, field, reason):
    folder, state, _ = sample
    source, launch = ungraded
    path = source / "run-0.jsonl"
    lines = path.read_bytes().splitlines(keepends=True)
    exchange = json.loads(json.loads(lines[0])["raw"])
    trace = exchange["trace"]
    if field in trace["meter"]:
        trace["meter"][field] += 1
    else:
        trace[field] = {"different": True}
    lines[0] = recording.original(json.dumps(exchange))
    path.write_bytes(b"".join(lines))
    _resign(source / "run-0.json", contest.recorder, receipts.RUN_HASH, archive=sha256(path.read_bytes()).hexdigest())
    abort(folder, state, contest.recorder, contest.billing, jobs=captured_jobs(source), launch=launch)
    with pytest.raises(ValueError, match=reason):
        check_abort(sample, launch)


def root(sample):
    return sample[0].parent if "cohort" in sample[1] else sample[0]


def store_inputs(folder, review, expenses):
    (folder / "readings-index.json").write_text(json.dumps(review))
    (folder / "expenses.json").write_text(json.dumps(expenses))


def assemble(sample, review, expenses, destination):
    store_inputs(sample[0], review, expenses)
    return recording.assemble(sample[2], root(sample), destination)


def prepare(sample):
    folder, _, trust = sample
    return recording.prepare(trust, folder, folder / "queue")


@pytest.mark.parametrize("sample", ("discovery", "confirmation"), indirect=True)
def test_record_before_reading(sample, contest):
    folder, state, trust = sample
    passes, _, _, _ = receipts.reconstruct(state, folder, trust)
    original, recorder, expenses = freeze_sample(sample, contest)
    (folder / "expenses.json").write_text(json.dumps(expenses))
    champion.main(["prepare-readings", str(folder),
                   str(folder / "queue"), str(folder / "readings-index.json")])
    review = read(folder / "readings-index.json")
    assert review["attempts"] == 6 * len(state["plan"]["cases"])
    queue = (folder / "queue").read_bytes()
    assert sha256(queue).hexdigest() == review["queue"]
    header, *rows = map(json.loads, queue.splitlines())
    assert header["scope"] == review["scope"]
    keys = [row["packet"] for row in rows]
    assert keys == sorted(set(keys))
    assert header["inventory"] == canonical(keys) and header["count"] == len(keys)
    evidence = folder / "evidence"
    signed = read(evidence / read(folder / "grades.json")["evidence"])
    for name in ("reader-a", "reader-b"):
        pin = signed[name]["archive"]
        assert keys == sorted(v["packet"] for _, v in receipts._archive_lines(evidence / pin, pin))
    assert set(review) == {"scope", "bindings", "attempts", "queue"}
    for row in rows:
        work = row["work"]
        assert set(work) == {"lane", "inputs", "response", "history", "steps"}
        assert work["lane"] in ("chat", "auto")
        assert "expected_" not in str(work) and "permitted" not in str(work)
    staging = folder / "assembled"
    champion.main(["assemble-captures", str(root(sample)), str(staging), str(folder / "out")])
    result, = read(folder / "out")["entries"]
    assert result["adapter"] == state["finalist"]
    target = staging / result["adapter"]
    document = read(folder / "grades.json")
    document.pop("signature")
    assert result["grade_request"] == document
    assert len(result["run_requests"]) == 2
    billing = {}
    for repeat, request in enumerate(result["run_requests"]):
        signed = read(folder / f"run-{repeat}.json")
        signed.pop("signature")
        signed.pop(receipts.RUN_HASH)
        pin = request["archive"]
        assert request == sponsor.unsigned(dict(signed, archive=pin), receipts.RUN_HASH)
        name = f"run-{repeat}.jsonl"
        rows = []
        for line, row in receipts._archive_lines(target / name, pin):
            billing[row["attempt"]] = sha256(line).hexdigest()
            rows.append(row)
        signed = sign_document(recorder, request, hash_field=receipts.RUN_HASH)
        (target / f"run-{repeat}.json").write_text(json.dumps(signed))
        expected = [json.loads(line) for line in (folder / name).read_bytes().splitlines()]
        for a, b in zip(rows, expected, strict=True):
            assert json.loads(a.pop("raw")) == json.loads(b.pop("raw"))
            assert a == b
        assert sha256((original / name).read_bytes()).hexdigest() == read(original / f"run-{repeat}.json")["archive"]
        assert len(rows) == len(passes[repeat]["rows"]) * 3
    grade = sign_document(contest.reviewer, result["grade_request"], hash_field=receipts.GRADES_HASH)
    (target / "grades.json").write_text(json.dumps(grade))
    shutil.copyfile(folder / "reservation.json", target / "reservation.json")
    shutil.copytree(folder / "evidence", target / "evidence")
    shutil.copytree(original, target / "original")
    store_inputs(target, review, expenses)
    launch = read(folder / "release.json")["launch"]
    report, _, _ = receipts.inspect_captures(state, target, trust, launch, {}, {})
    assert report["attempts"] == len(billing) == review["attempts"]
    # The fixture bills one unit per job plus one fixed unit on the first sorted attempt.
    first = min(billing)
    charges = {key: 1 + (attempt == first) for attempt, key in billing.items()}
    settle(target, recorder, contest.billing, charges, launch=launch, overhead=1)
    assert receipts.reconstruct(state, target, trust)[0] == passes
    with pytest.raises(FileExistsError):
        recording.assemble(trust, root(sample), staging)


@pytest.mark.parametrize("fault", ("changed", "wrong-state", "order", "missing", "extra", "false-grade"))
def test_assembly_requires_the_complete_originals_and_results(sample, recorded, fault):
    folder, state, trust = sample
    original, recorder, expenses = recorded
    review = prepare(sample)
    if fault == "changed":
        with (original / "run-1.jsonl").open("ab") as stream:
            stream.write(b" ")
    elif fault == "wrong-state":
        review["scope"] = canonical("other reservation")
    elif fault == "order":
        freeze(original, recorder, finished=read(original / "run-0.json")["started"])
    elif fault == "missing":
        expenses.pop("evidence")
    elif fault == "extra":
        expenses["grades"] = {}
    else:
        expenses["evidence"] = read(folder / "reservation.json")["claim"]
    with pytest.raises(ValueError):
        assemble(sample, review, expenses, folder / "invalid")
    assert not list((folder / "invalid").rglob("*.jsonl"))


@pytest.mark.parametrize("fault", ("pregraded", "billing", "unblinded", "out-of-order", "substitution"))
def test_bad_originals_never_create_a_reader_file(sample, recorded, fault):
    folder, state, trust = sample
    original, recorder, _ = recorded
    path = original / "run-1.jsonl"
    lines = path.read_bytes().splitlines(keepends=True)
    i = next(i for i, line in enumerate(lines) if state["plan"]["cases"][json.loads(line)["case"]]["lane"] == "chat")
    row = json.loads(lines[i])
    exchange = json.loads(row["raw"])
    trace = exchange["trace"]
    if fault == "pregraded":
        row["result"] = "pass"
    elif fault == "billing":
        trace["overhead_micros"] = 0
    elif fault == "unblinded":
        text = state["finalist"]
        exchange["response"] = trace["final_response"] = {"draft": text}
        trace["events"][-1]["output"] = text
    elif fault == "substitution":
        trace["model_input"] = {"other": True}
    if fault == "out-of-order":
        lines[0], lines[1] = lines[1], lines[0]
    else:
        row["raw"] = json.dumps(exchange)
        lines[i] = (json.dumps(row, separators=(",", ":")) + "\n").encode()
    data = b"".join(lines)
    path.write_bytes(data)
    freeze(original, recorder)
    with pytest.raises(ValueError):
        prepare(sample)
    assert not (folder / "queue").exists()


def test_finish_keeps_the_exact_exchange_bytes():
    from test_miner_recording import execute, request

    req = request("chat", True)
    response, trace, _ = execute(req["inputs"], "chat", "base", canonical("meter"), 10)
    trace["events"].append(dict(kind="log", data=1))
    for pairs in (dict(trace=trace, response=response, request=req), dict(request=req, response=response, trace=trace)):
        raw = (json.dumps(pairs, indent=1).replace('"data": 1', '"data": 1.000000000000000003')
               .replace('"trace":', '"tr\\u0061ce" :').replace("Ana", "\\u0041na"))
        line = recording.original(raw)
        edited = json.loads(recording.finish(line, "pass", 7))["raw"]
        assert edited == raw.replace('"tr\\u0061ce" : {', '"tr\\u0061ce" : {"overhead_micros":7,')


def change_recorded(source, recorder, fault):
    path = source / "run-1.jsonl"
    lines = path.read_bytes().splitlines(keepends=True)
    for index, line in enumerate(lines):
        row = json.loads(line)
        exchange = json.loads(row["raw"])
        request, trace = exchange["request"], exchange["trace"]
        if request["lane"] != "chat" or "controls" not in request["expected_draft"]:
            continue
        if fault == "free":
            trace["events"][0]["cost_micros"] = 0
        elif fault == "job":
            trace["events"][0]["cost_micros"] = 7
        elif fault == "tokens":
            trace["events"][0]["tokens"] = trace["meter"]["tokens"] = 126
        elif fault == "control":
            text = request["expected_draft"]["controls"]["reject"]
            trace["final_response"]["draft"] = exchange["response"]["draft"] = trace["events"][-1]["output"] = text
        else:
            raise AssertionError(fault)
        lines[index] = recording.original(json.dumps(exchange))
        break
    else:
        raise AssertionError("no control packet")
    path.write_bytes(b"".join(lines))
    freeze(source, recorder)


@pytest.mark.parametrize("fault,reason", [("job", "job budget exceeded"), ("tokens", "workflow limit exceeded")])
def test_reader_queue_requires_prepaid_originals(sample, recorded, fault, reason):
    change_recorded(*recorded[:2], fault)
    with pytest.raises(ValueError, match=reason):
        prepare(sample)
    assert not (sample[0] / "queue").exists()


@pytest.mark.parametrize("fault,reason", [
    ("control", "failed blind reader control"),
    ("free", "invalid ranked cost"),
    ("overhead", "overhead exceeds fixed and review prepayment"),
    ("digest", "changed review inventory"),
])
def test_grades_and_charges_match_review(sample, recorded, fault, reason):
    folder, _, trust = sample
    if fault in ("control", "free"):
        change_recorded(*recorded[:2], fault)
    review = prepare(sample)
    expenses = recorded[2]
    if fault == "control":
        # Even unanimously signed approvals cannot override a known bad reply.
        packets = [json.loads(line)["packet"] for line in (folder / "queue").read_bytes().splitlines()[1:]]
        expenses["evidence"] = blind_evidence(folder, canonical(sample[1]), dict.fromkeys(packets, "pass"), overhead=1)
    elif fault == "overhead":
        expenses["overhead_micros"] = 999999
    elif fault == "digest":
        review["queue"] = canonical("different queue")
    with pytest.raises(ValueError, match=reason):
        assemble(sample, review, expenses, folder / "blocked")
    assert not list((folder / "blocked").rglob("*.jsonl"))


@pytest.mark.parametrize("fault", ["wrong-signer", "worker", "repeat", "signature"])
def test_ungraded_sources_need_live_round_custody(sample, recorded, contest, fault):
    source, signer, _ = recorded
    if fault == "wrong-signer":
        freeze(source, contest.reviewer)
    elif fault == "worker":
        freeze(source, signer, device=canonical("other worker"))
    elif fault == "repeat":
        freeze(source, signer, session=read(source / "run-0.json")["session"])
    else:
        doc = read(source / "run-1.json")
        doc["session"] = canonical("substitution")
        (source / "run-1.json").write_text(json.dumps(doc))
    with pytest.raises(ValueError):
        prepare(sample)
    assert not (sample[0] / "queue").exists()


def test_closed_discovery_cannot_issue_new_archives(sample, contest):
    folder, _, trust = sample
    direct = shutil.copytree(folder.parent, contest.root / "completed")
    recorded = freeze_sample(sample, contest)
    index = prepare(sample)
    champion.compare(trust, direct)
    with pytest.raises(ValueError, match="no open workflow"):
        assemble(sample, index, recorded[2], folder / "closed")
    assert not list((folder / "closed").rglob("*.jsonl"))


def test_original_and_completed_line_caps(monkeypatch):
    from test_miner_recording import execute, request

    req = request("decision", True)
    response, trace, _ = execute(req["inputs"], "decision", "base", canonical("attempt"), 10)
    raw = json.dumps(dict(request=req, response=response, trace=trace))
    line = recording.original(raw)
    monkeypatch.setattr(exchanges, "LINE_LIMIT", len(line))
    assert recording.original(raw) == line
    with pytest.raises(ValueError, match="oversized"):
        recording.finish(line, "pass", 1)
    with pytest.raises(ValueError, match="oversized"):
        recording.original(raw + " ")


def paired(contest, fault):
    x = contest
    draw = champion.begin(x.trust, *cohort(x, "shared", 2))
    directory = x.root / "shared"
    for i in range(2):
        state = champion.entrant(draw, i)
        folder = directory / state["finalist"]
        if i and fault == "missing":
            break
        launch = register_launch(x, folder)
        archive(folder, state, x.recorder, x.billing, x.reviewer, launch=launch, gain="tokens", overhead=1)
        sample = (folder, state, x.trust)
        original, _, expenses = freeze_sample(sample, x)
        if not i:
            session = read(original / "run-1.json")["session"]
        elif fault == "session":
            freeze(original, x.recorder, session=session)
        review = prepare(sample)
        if i and fault == "votes":
            # A legitimate hold can be judged incomplete. Both entrants saw the identical packet.
            queue = (folder / "queue").read_bytes().splitlines()[1:]
            key = next(row["packet"] for row in map(json.loads, queue)
                       if row["work"]["response"].get("status") == "held")
            evidence = folder / "evidence"
            index = read(evidence / expenses["evidence"])
            pin = index["reader-a"]["archive"]
            reviews = {row["packet"]: receipts._rating(row["rating"])
                       for _, row in receipts._archive_lines(evidence / pin, pin)}
            assert reviews[key] == "pass"
            reviews[key] = "miss"
            expenses["evidence"] = blind_evidence(folder, canonical(state), reviews, overhead=1)
        store_inputs(folder, review, expenses)
    return directory


@pytest.mark.parametrize("fault,reason", [
    ("none", None),
    ("votes", "inconsistent cohort grades"),
    ("session", "reused evidence"),
    ("missing", "missing registered launch"),
])
def test_all_contenders_checked_before_any_signature(contest, fault, reason):
    directory = paired(contest, fault)
    before = champion.status(contest.trust)
    staging = directory / "staged"
    output = directory / "requests"
    args = ["assemble-captures", str(directory), str(staging), str(output)]
    if reason:
        with pytest.raises(ValueError, match=reason):
            champion.main(args)
        assert not output.exists()
    else:
        champion.main(args)
        entries = read(output)["entries"]
        assert len(entries) == 2
        assert [row["adapter"] for row in entries] == [item["adapter"] for item in before["plan"]["entries"]]
        for row in entries:
            assert len(row["run_requests"]) == 2
            for i, request in enumerate(row["run_requests"]):
                path = staging / row["adapter"] / f"run-{i}.jsonl"
                assert sha256(path.read_bytes()).hexdigest() == request["archive"]
    assert champion.status(contest.trust) == before
