"""End-to-end, signed offline tournament with synthetic receipts and no model calls."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from types import SimpleNamespace
import json

from bittensor_wallet import Keypair
import pytest

from lab_arena.signing import LocalSigner, sign_document
from test_miner_champion_records import (
    FINAL_FAMILIES, archive, assignment, deposit_data, fixture_pool, prepay, synthetic_clock, worker,
)
from test_miner_champion_records import baseline, fixture_chain, rewrite_trace, source_map, transfer_sources
from test_miner_champion_records import AUDITOR_PIN, MINERS, audit_queue, return_audit
from test_miner_funding import FIXTURE_ISSUER
from tools.miner_training import access, champion as c, custody, funding, receipts, shadow, sponsor
from tools.miner_training.benchmark import write
from tools.miner_training.screen import canonical, commitment, read


def arena(root, monkeypatch, count, *, genesis=None, reference=None):
    synthetic_clock(monkeypatch)
    spool = root / "ledger"
    spool.mkdir(mode=0o700)
    (spool / "sales.sqlite").touch(mode=0o600)
    monkeypatch.setattr(shadow, "SPOOL", spool)
    monkeypatch.setattr(shadow, "TRUST", root / "trust")
    issuer = FIXTURE_ISSUER
    recorder, reviewer, billing = (LocalSigner.generate() for _ in range(3))

    def pin(signer):
        return dict(der=signer.public_key_der.hex(), hash=signer.public_key_hash)

    policy = dict(genesis=genesis or canonical("genesis"), reference=reference or canonical("reference"),
                  families=count)
    trust = {"champion": policy, sponsor.LEASE_HASH: pin(issuer), sponsor.RETURN_HASH: pin(reviewer),
             custody.PROOF_HASH: pin(recorder), funding.FUND_HASH: pin(billing), receipts.AUDIT_HASH: AUDITOR_PIN}
    write(shadow.TRUST, trust)
    return SimpleNamespace(root=root, trust=trust, policy=policy, issuer=issuer,
                           recorder=recorder, reviewer=reviewer, billing=billing)


@pytest.fixture
def contest(tmp_path, monkeypatch):
    monkeypatch.setattr(c, "MIN_FAMILIES", FINAL_FAMILIES)
    x = arena(tmp_path, monkeypatch, FINAL_FAMILIES)
    # These controller tests use symbolic tensor IDs. The signed participant
    # CLI test and intake tests run the verifier on actual safetensors.
    x.inspections = []
    monkeypatch.setattr(c, "check_assets", lambda folder, slate, *, exposed: x.inspections.append(list(exposed)))
    return x


def cohort(x, name, size=1, *, first_adapter=None):
    protocol = canonical(["protocol", name])
    parent = c.status(x.trust)["champion"]
    slate = dict(parent=parent, protocol=protocol, reference=x.policy["reference"], entries=[], offers=[])
    for index in range(size):
        wallet = Keypair.create_from_uri("//" + MINERS[index])
        adapter = first_adapter if index == 0 and first_adapter else canonical([name, index])
        entry = dict(hotkey=wallet.ss58_address, adapter=adapter, recipe=canonical("recipe"),
                     salt=canonical(["salt", adapter]))
        sealed = dict(hotkey=entry["hotkey"], commitment=commitment(protocol, **entry))
        slate["entries"].append(entry)
        slate["offers"].append(sponsor.offer(wallet, protocol, sealed, sha256(deposit_data(sealed)).hexdigest(), 1500))
    pool = fixture_pool(sponsor.FAMILIES, name + "-discovery")
    holdout = fixture_pool(x.policy["families"], name + "-confirmation")
    folder = x.root / name
    baseline(folder, x.reviewer, slate, pool, holdout)
    with c.ledger(x.trust) as (db, state):
        request = c.request(db, state, x.trust, slate, pool, holdout, folder)
    lock = sign_document(x.issuer, request, hash_field=c.ROUND_HASH)
    for e, offer in zip(slate["entries"], slate["offers"]):
        prepay(folder / e["adapter"], x.billing, offer, protocol, canonical(lock), 192, "discovery", issuer=x.issuer)
    write(folder / "assignment.json", assignment(x.issuer, "discovery", canonical(lock)))
    return slate, pool, holdout, lock, folder


def register_launch(x, folder, device=None):
    state = c.status(x.trust)
    observation = access.launch(fixture_chain(), state["assignment"], worker=worker(folder, device))
    request = c.launch_request(x.trust, folder, observation)
    signed = sign_document(x.recorder, request, hash_field=c.LAUNCH_HASH)
    return c.launch(x.trust, folder, signed)["launch"]


def screen_round(x, name, gains):
    inputs = cohort(x, name, len(gains))
    draw = c.begin(x.trust, *inputs)
    folder = x.root / name
    for i, gain in enumerate(gains):
        chosen = c.entrant(draw, i)
        entry_folder = folder / chosen["finalist"]
        launch = register_launch(x, entry_folder)
        archive(entry_folder, chosen, x.recorder, x.billing, x.reviewer, gain=gain, launch=launch)
    state = c.compare(x.trust, folder)
    if state["stage"] == "retained":
        return state
    assert state["stage"] == "nominated" and not state["plan"]["cases"]
    confirm = x.root / str(state["round"])
    prepay(confirm, x.billing, state["offer"], state["plan"]["protocol"], canonical(state),
           x.policy["families"] * 6, "confirmation", issuer=x.issuer)
    transfer_sources(folder, confirm)
    write(confirm / "assignment.json", assignment(x.issuer, "confirmation", canonical(state)))
    return c.confirm_draw(x.trust, inputs[2], confirm)


def audit_round(folder):
    c.main(["audit", str(folder), str(folder / "blind")])
    return_audit(folder, audit_queue(folder / "blind"))


def closing_request(x, state, gain):
    folder = x.root / str(state["round"])
    launch = register_launch(x, folder)
    archive(folder, state, x.recorder, x.billing, x.reviewer, gain=gain, launch=launch)
    audit_round(folder)
    c.main(["review", str(folder), str(folder / "request")])
    review = sign_document(x.reviewer, read(folder / "request"), hash_field=c.REVIEW_HASH)
    return folder, review


def closing(x, state, gain):
    folder, review = closing_request(x, state, gain)
    write(folder / "signed", review)
    c.main(["finish", str(folder), str(folder / "signed"), str(folder / "result")])
    return read(folder / "result")


def test_workflow_launch_requires_worker_evidence(contest):
    state = c.begin(contest.trust, *cohort(contest, "approval"))
    scope = c.entrant(state, 0)
    folder = contest.root / "approval" / scope["finalist"]
    stake_only = access.launch(fixture_chain(), state["assignment"])
    with pytest.raises(ValueError, match="worker"):
        c.launch_request(contest.trust, folder, stake_only)
    with pytest.raises(ValueError, match="registered launch"):
        c.launch_status(contest.trust, scope["reservation"])


@pytest.mark.parametrize("fault,reason", [
    ("reservation", "worker reservation"), ("hardware", "worker hardware"), ("device", "sha256"),
    ("allocation", "worker evidence"), ("isolation", "worker evidence"), ("extra", "expected"),
    ("expires", "worker window"),
])
def test_worker_scope_before_custodian_signature(contest, fault, reason):
    state = c.begin(contest.trust, *cohort(contest, "scope"))
    folder = contest.root / "scope" / c.entrant(state, 0)["finalist"]
    proof = worker(folder)
    changes = dict(reservation="other", hardware=canonical("other"), device="model name only",
                   allocation=proof["isolation"], isolation=read(folder / "reservation.json")["claim"],
                   extra=None, expires=int(c.time.time()) + 1)
    proof[fault] = changes[fault]
    observation = access.launch(fixture_chain(), state["assignment"], worker=proof)
    with pytest.raises(ValueError, match=reason):
        c.launch_request(contest.trust, folder, observation)


def test_original_worker_records_rechecked_at_registration_and_replay(contest):
    x = contest
    state = c.begin(x.trust, *cohort(x, "originals"))
    scope = c.entrant(state, 0)
    folder = x.root / "originals" / scope["finalist"]
    proof = worker(folder)
    observation = access.launch(fixture_chain(), state["assignment"], worker=proof)
    request = c.launch_request(x.trust, folder, observation)
    signed = sign_document(x.recorder, request, hash_field=c.LAUNCH_HASH)
    allocation = folder / "evidence" / proof["allocation"]
    raw = allocation.read_bytes()
    allocation.write_bytes(b"another booking")
    with pytest.raises(ValueError, match="original"):
        c.launch(x.trust, folder, signed)
    with pytest.raises(ValueError, match="registered launch"):
        c.launch_status(x.trust, scope["reservation"])
    allocation.write_bytes(raw)
    launch = c.launch(x.trust, folder, signed)["launch"]
    assert launch["worker"] == proof
    archive(folder, scope, x.recorder, x.billing, x.reviewer, launch=launch)
    (folder / "evidence" / proof["isolation"]).write_bytes(b"replaced after launch")
    with pytest.raises(ValueError, match="original"):
        c.check_captures(x.trust, folder.parent)
    with pytest.raises(ValueError, match="original"):
        c.compare(x.trust, folder.parent)
    assert c.status(x.trust) == state


def test_overlap_rejected_before_registering_second_launch(contest):
    x = contest
    state = c.begin(x.trust, *cohort(x, "overlapping", 2))
    first, second = [x.root / "overlapping" / c.entrant(state, i)["finalist"] for i in range(2)]
    observed = access.launch(fixture_chain(), state["assignment"], worker=worker(second, "same-hardware-id"))
    pending = c.launch_request(x.trust, second, observed)
    register_launch(x, first, "same-hardware-id")
    with pytest.raises(ValueError, match="overlapping GPU"):
        c.launch(x.trust, second, sign_document(x.recorder, pending, hash_field=c.LAUNCH_HASH))
    with pytest.raises(ValueError, match="registered launch"):
        c.launch_status(x.trust, c.entrant(state, 1)["reservation"])


def test_worker_window_counts_timed_work_and_allows_adjacent_bookings(contest):
    x = contest
    state = c.begin(x.trust, *cohort(x, "windows", 2))
    first, second = [x.root / "windows" / c.entrant(state, i)["finalist"] for i in range(2)]
    # Freshness + 1,152 jobs at 125 ms + fixed overhead. Reading can happen later.
    end = int(c.time.time()) + 600 + 144 + 30
    record = worker(first, "unit")
    for when in (end - 1, end):
        observed = access.launch(fixture_chain(), state["assignment"], worker=dict(record, expires=when))
        if when < end:
            with pytest.raises(ValueError, match="worker window"):
                c.launch_request(x.trust, first, observed)
            continue
        request = c.launch_request(x.trust, first, observed)
        c.launch(x.trust, first, sign_document(x.recorder, request, hash_field=c.LAUNCH_HASH))
    c.time.now = end - 1
    with pytest.raises(ValueError, match="overlapping GPU"):
        register_launch(x, second, "unit")
    c.time.now = end
    assert register_launch(x, second, "unit")["issued"] == end


def test_each_workflow_registration_retains_its_own_allocation(contest):
    x = contest
    state = c.begin(x.trust, *cohort(x, "unique", 2))
    first, second = [x.root / "unique" / c.entrant(state, i)["finalist"] for i in range(2)]
    proof = register_launch(x, first)["worker"]
    current = worker(second)
    pin = proof["allocation"]
    (second / "evidence" / pin).write_bytes((first / "evidence" / pin).read_bytes())
    borrowed = dict(current, allocation=pin)
    observation = access.launch(fixture_chain(), state["assignment"], worker=borrowed)
    request = c.launch_request(x.trust, second, observation)
    with pytest.raises(ValueError, match="reused evidence"):
        c.launch(x.trust, second, sign_document(x.recorder, request, hash_field=c.LAUNCH_HASH))
    assert register_launch(x, second)["worker"] == current


def test_both_restarts_must_match_the_registered_device(contest):
    x = contest
    state = c.begin(x.trust, *cohort(x, "allocated"))
    scope = c.entrant(state, 0)
    folder = x.root / "allocated" / scope["finalist"]
    launch = register_launch(x, folder)
    archive(folder, scope, x.recorder, x.billing, x.reviewer, device="gpu-2", launch=launch)
    with pytest.raises(ValueError, match="device"):
        c.check_captures(x.trust, folder.parent)
    with pytest.raises(ValueError, match="device"):
        c.compare(x.trust, folder.parent)
    assert c.status(x.trust) == state


def test_original_build_required_before_handing_over_work(contest, monkeypatch):
    x = contest
    state = c.begin(x.trust, *cohort(x, "build"))
    scope = c.entrant(state, 0)
    folder = x.root / "build" / scope["finalist"]
    observation = access.launch(fixture_chain(), state["assignment"], worker=worker(folder))
    request = c.launch_request(x.trust, folder, observation)
    signed = sign_document(x.recorder, request, hash_field=c.LAUNCH_HASH)
    monkeypatch.setattr(sponsor, "build_digest", lambda: canonical("later build"))
    with pytest.raises(ValueError, match="different discovery build"):
        c.launch(x.trust, folder, signed)
    assert c.status(x.trust) == state
    with pytest.raises(ValueError, match="registered launch"):
        c.launch_status(x.trust, scope["reservation"])


@pytest.mark.parametrize("stage", ["discovery", "confirmation"])
def test_check_captures_before_review_and_settlement(contest, stage):
    x = contest
    if stage == "discovery":
        state = c.begin(x.trust, *cohort(x, "inspect"))
        scope = c.entrant(state, 0)
        folder = x.root / "inspect" / scope["finalist"]
    else:
        state = scope = screen_round(x, "inspect", ["quality"])
        folder = x.root / str(state["round"])
    directory = folder.parent if stage == "discovery" else folder
    with pytest.raises(ValueError, match="registered launch"):
        c.check_captures(x.trust, directory)
    launch = register_launch(x, folder)
    archive(folder, scope, x.recorder, x.billing, x.reviewer, launch=launch, overhead=12, capture_only=True)
    original = {p.name: p.read_bytes() for p in folder.glob("run-*")}
    output = x.root / "checked"
    c.main(["check-captures", str(directory), str(output)])
    count = len(scope["plan"]["cases"]) * 6
    check = dict(reservation=scope["reservation"], launch=canonical(launch), grades=None,
                 captures=[read(folder / f"run-{i}.json")[receipts.RUN_HASH] for i in sponsor.REPEATS],
                 attempts=count, direct_micros=count, overhead_micros=12)
    expected = dict(**c.HOLD, stage="captures_only", unregistered=0, checks=[check])
    assert read(output) == c.check_captures(x.trust, directory) == expected
    assert c.status(x.trust) == state
    assert all(not (folder / file).exists() for file in ("invoice.json", "grades.json", "release.json"))
    assert original == {p.name: p.read_bytes() for p in folder.glob("run-*")}
    with pytest.raises(ValueError, match="artifact_file_unavailable"):
        receipts.reconstruct(scope, folder, x.trust)
    target = folder / "run-1.jsonl"
    target.write_bytes(original[target.name][:-1])
    with pytest.raises(ValueError, match="torn|changed capture"):
        c.check_captures(x.trust, directory)
    assert c.status(x.trust) == state


@pytest.mark.parametrize("fault", ["unregistered", "budget", "stale", "abort"])
def test_check_captures_requires_consistent_originals_and_budget(contest, fault):
    x = contest
    state = c.begin(x.trust, *cohort(x, "precheck"))
    scope = c.entrant(state, 0)
    directory = x.root / "precheck"
    folder = directory / scope["finalist"]
    launch = register_launch(x, folder)
    if fault == "unregistered":
        launch = dict(launch, registration=canonical("unregistered"))
    archive(folder, scope, x.recorder, x.billing, x.reviewer, launch=launch,
            overhead=1500 if fault == "budget" else 0, capture_only=True)
    if fault == "stale":
        (folder / "run-1.json").rename(x.root / "detached-manifest")
    if fault == "abort":
        (folder / "abort.json").write_bytes(b"stopped")
    reason = {"unregistered": "launch commitment", "budget": "prepayment",
              "stale": "incomplete.*capture", "abort": "conflicting"}
    with pytest.raises(ValueError, match=reason[fault]):
        c.check_captures(x.trust, directory)
    assert c.status(x.trust) == state


@pytest.mark.parametrize("fault", ["none", "wrong_reader_scope", "partial"])
def test_check_captures_cross_checks_registered_discovery(contest, fault):
    x = contest
    directory = x.root / "team"
    state = c.begin(x.trust, *cohort(x, "team", 2))
    for i in range(2):
        if fault == "partial" and i:
            break
        scope = c.entrant(state, i)
        folder = directory / scope["finalist"]
        launch = register_launch(x, folder)
        archive(folder, scope, x.recorder, x.billing, x.reviewer, launch=launch)
        if fault == "wrong_reader_scope":
            if i == 0:
                other = (folder / "grades.json").read_bytes()
            else:
                (folder / "grades.json").write_bytes(other)
    if fault == "wrong_reader_scope":
        with pytest.raises(ValueError, match="unverified blind grades"):
            c.check_captures(x.trust, directory)
    else:
        result = c.check_captures(x.trust, directory)
        assert result["unregistered"] == int(fault == "partial")
        assert len(result["checks"]) == 2 - result["unregistered"]
        assert all(item["grades"] for item in result["checks"])
        if fault == "none":
            assert c.compare(x.trust, directory)["stage"] == "retained"
            return
    assert c.status(x.trust) == state


@pytest.mark.parametrize("fault", ["zero", "reused", "new_launch"])
def test_check_captures_rejects_unbillable_or_changed_work(contest, fault, monkeypatch):
    x = contest
    directory = x.root / "checks"
    state = c.begin(x.trust, *cohort(x, "checks", 2))
    scope = c.entrant(state, 0)
    folder = directory / scope["finalist"]
    launch = register_launch(x, folder)
    archive(folder, scope, x.recorder, x.billing, x.reviewer, launch=launch)
    if fault == "zero":
        rewrite_trace(folder, 0, x.recorder, read(folder / "invoice.json")["charges"],
                      lambda trace: trace["events"][0].update(cost_micros=0))
    elif fault == "reused":
        with c.ledger(x.trust) as (db, _):
            funding.consume(db, canonical("past"), [read(folder / "run-1.json")["session"]])
    else:
        inspect = receipts.inspect_captures

        def race(*args):
            checked = inspect(*args)
            register_launch(x, directory / c.entrant(state, 1)["finalist"])
            return checked

        monkeypatch.setattr(receipts, "inspect_captures", race)
    reason = {"zero": "invalid ranked cost", "reused": "reused evidence", "new_launch": "round already advanced"}
    with pytest.raises(ValueError, match=reason[fault]):
        c.check_captures(x.trust, directory)
    assert c.status(x.trust) == state


def test_two_successive_champions_share_one_lineage(contest, capsys):
    x = contest
    first = screen_round(x, "one", ["tokens", "quality"])
    assert first["finalist"] == canonical(["one", 1])
    assert [r["signals"] for r in first["standings"]] == [["tokens"], ["quality"]]
    win = closing(x, first, "quality")
    assert win["stage"] == "replaced" and win["claims"] == ["quality"]
    second = screen_round(x, "two", ["wall_ms"])
    assert second["plan"]["parent"] == win["champion"] == first["finalist"]
    win2 = closing(x, second, "wall_ms")
    assert win2["champion"] == second["finalist"] and win2["claims"] == ["wall_ms"]
    assert win2["incumbent"] == win["champion"] and win2["round"] == 2
    assert all(not win2[k] for k in ("authorized", "emission_bps", "training", "production"))
    c.main(["status", str(x.root / "current")])
    assert read(x.root / "current") == win2
    assert all(set(json.loads(line)) == {*c.HOLD, "stage", "digest"}
               for line in capsys.readouterr().out.splitlines())
    with pytest.raises(ValueError):
        c.finish(x.trust, x.root / "2", win2["review"])


@pytest.mark.parametrize("discovery,confirmation,signals,claims", [
    ("tokens", "tokens", ["tokens"], ["tokens"]),
    ("tokens", "wall_ms", ["wall_ms"], []),
    ("wall_ms", "tokens", ["tokens"], []),
    ("tokens+wall_ms", "wall_ms", ["wall_ms"], ["wall_ms"]),
    ("tokens", "tokens+wall_ms", ["tokens", "wall_ms"], ["tokens"]),
    ("tokens+wall_ms", "tokens+wall_ms", ["tokens", "wall_ms"], ["tokens", "wall_ms"]),
    # Too few shared successes to confirm the efficiency gains alongside the sales gain.
    ("quality+tokens+wall_ms", "quality+tokens+wall_ms", ["quality"], ["quality"]),
    ("tokens", "unsafe", [], []),
    ("tokens", "none", [], []),
    ("tokens", "quality", ["quality"], []),
    ("tokens", "expensive", [], []),
])
def test_only_repeated_signal_can_win(contest, discovery, confirmation, signals, claims):
    state = screen_round(contest, "one", [discovery])
    assert state["signals"] == discovery.split("+")
    result = closing(contest, state, confirmation)
    assert result["review"]["result"]["signals"] == signals
    assert result["claims"] == claims
    assert result["stage"] == ("replaced" if claims else "retained")
    assert result["champion"] == (state["finalist"] if claims else contest.policy["genesis"])
    assert result["review"]["previous"] == canonical(state)
    assert c.status(contest.trust) == result


@pytest.mark.parametrize("same_device,warmup", [(True, 0), (False, 0), (True, 3), (False, 3)])
def test_simultaneous_comparisons_cannot_share_dedicated_hardware(contest, same_device, warmup, monkeypatch):
    x = contest
    inputs = cohort(x, "capacity", 2)
    state = c.begin(x.trust, *inputs)
    start = c.time.time()
    for index in (0, 1):
        # With a warmup only the setup overlaps, not the two measured jobs.
        c.time.now = c.time.now - 2 if warmup and index else start
        contender = c.entrant(state, index)
        folder = inputs[-1] / contender["finalist"]
        device = "gpu-1" if same_device else f"gpu-{index}"
        # Exercise capture replay independently of the new advance booking check.
        with monkeypatch.context() as booking:
            booking.setattr(c, "_check_worker_windows", lambda *args: None)
            launch = register_launch(x, folder, device)
        archive(folder, contender, x.recorder, x.billing, x.reviewer, launch=launch,
                device=device, warmup=warmup if index else 0)
    if same_device:
        with pytest.raises(ValueError, match="overlapping GPU"):
            c.check_captures(x.trust, inputs[-1])
        with pytest.raises(ValueError, match="overlapping GPU"):
            c.compare(x.trust, inputs[-1])
        assert c.status(x.trust) == state
    else:
        assert c.compare(x.trust, inputs[-1])["reason"] == "tie"


def test_tied_slate_retains_champion(contest):
    state = screen_round(contest, "one", ["quality", "quality"])
    assert state["stage"] == "retained" and state["reason"] == "tie"
    assert state["champion"] == contest.policy["genesis"]


@pytest.mark.parametrize("third", ["none", "wall_ms"])
def test_only_top_tied_miners_receive_a_tie_statement(contest, third):
    from lab_arena.signing import signing_key_document

    closed = screen_round(contest, "three", ["quality", third, "quality"])
    assert closed["stage"] == "retained" and closed["reason"] == "tie"
    with c.ledger(contest.trust) as (db, _):
        draw = json.loads(db.execute("SELECT record FROM champion_events WHERE digest=?",
                                     (closed["previous"],)).fetchone()[0])
    for offer, expected in zip(draw["offers"], ("tie", "not_nominated", "tie"), strict=True):
        unsigned = c.statement(contest.trust, offer, canonical(closed))
        signed = sign_document(contest.reviewer, unsigned, hash_field=c.STATEMENT_HASH)
        key = signing_key_document(contest.reviewer.public_key_der)
        report = c.verify_statement(signed, offer, key, contest.reviewer.public_key_hash)
        assert report["outcome"] == expected
        assert len(report["balances"]) == 1 and not report["claims"]
        assert "standings" not in signed


@pytest.mark.parametrize("gains", [["none"], ["wall_ms", "wall_ms"]])
def test_scored_work_cannot_reenter_by_changing_the_protocol(contest, gains):
    x = contest
    result = screen_round(x, "first", gains)
    assert result["stage"] == "retained"
    for index in range(len(gains)):
        with pytest.raises(ValueError, match="already exposed"):
            cohort(x, f"second-{index}", first_adapter=canonical(["first", index]))
    assert c.status(x.trust) == result
    assert c.begin(x.trust, *cohort(x, "fresh"))["stage"] == "discovery"


def test_cancellation_cannot_buy_another_draw_for_exposed_work(contest):
    from test_miner_champion_records import settle

    x = contest
    inputs = cohort(x, "early", 2)
    state = c.begin(x.trust, *inputs)
    completed, unused = [c.entrant(state, i) for i in range(2)]
    folder = inputs[-1] / completed["finalist"]
    archive(folder, completed, x.recorder, x.billing, x.reviewer, gain="quality",
            launch=register_launch(x, folder))
    settle(inputs[-1] / unused["finalist"], x.recorder, x.billing, {})
    stop = sponsor.unsigned(dict(previous=canonical(state), incident=canonical("stop")), c.STOP_HASH)
    closed = c.cancel(x.trust, sign_document(x.issuer, stop, hash_field=c.STOP_HASH), inputs[-1])
    assert closed["stage"] == "cancelled"
    with pytest.raises(ValueError, match="already exposed"):
        cohort(x, "retry", first_adapter=completed["finalist"])
    fresh = cohort(x, "new", first_adapter=unused["finalist"])
    assert x.inspections[-1] == [(str(inputs[-1]), inputs[0]["offers"][0]["lease"], completed["finalist"])]
    assert c.begin(x.trust, *fresh)["stage"] == "discovery"
    assert x.inspections[-1] == x.inspections[-2]


def test_busy_ledger_stops_before_draw_and_retries_same_lock(contest, monkeypatch):
    import sqlite3

    x = contest
    inputs = cohort(x, "contention")
    connect = sqlite3.connect
    with c.ledger(x.trust) as (db, state):
        with monkeypatch.context() as patch:
            patch.setattr(sqlite3, "connect", lambda *a, **kw: connect(*a, **{**kw, "timeout": 0}))
            with pytest.raises(ValueError, match="ledger busy"):
                c.begin(x.trust, *inputs)
        assert state["stage"] == "ready"
        for table in ("used", "retired", "champion_registry", "champion_events"):
            assert db.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0] == 0
    assert c.begin(x.trust, *inputs)["stage"] == "discovery"
    with pytest.raises(ValueError, match="round in progress"):
        c.begin(x.trust, *inputs)


def test_no_redraw_or_reuse_after_cancellation(contest):
    x = contest
    inputs = cohort(x, "one")

    def start(_):
        try:
            return c.begin(x.trust, *inputs)["stage"]
        except ValueError as exc:
            assert "round in progress" in str(exc) or "ledger busy" in str(exc)
            return "blocked"

    with ThreadPoolExecutor(max_workers=2) as pool:
        assert sorted(pool.map(start, range(2))) == ["blocked", "discovery"]
    head = c.status(x.trust)
    stop = sponsor.unsigned(dict(previous=canonical(head), incident=canonical("incident")), c.STOP_HASH)
    signed = sign_document(x.issuer, stop, hash_field=c.STOP_HASH)
    with pytest.raises(ValueError, match="settlement"):
        c.cancel(x.trust, signed)
    assert c.status(x.trust) == head
    from test_miner_champion_records import settle
    folder = inputs[-1] / inputs[0]["entries"][0]["adapter"]
    settle(folder, x.recorder, x.billing, {})
    assert c.cancel(x.trust, signed, inputs[-1])["champion"] == x.policy["genesis"]
    with pytest.raises(ValueError):
        c.cancel(x.trust, signed)
    with pytest.raises(ValueError, match="fresh families"):
        cohort(x, "one")
    with pytest.raises(ValueError, match="wrong round lock"):
        c.begin(x.trust, *cohort(x, "two")[:3], *inputs[-2:])
    assert c.status(x.trust)["stage"] == "cancelled"


def test_bad_or_stale_review_keeps_signed_round_open(contest):
    x = contest
    state = screen_round(x, "one", ["quality"])
    folder = x.root / str(state["round"])
    launch = register_launch(x, folder)
    archive(folder, state, x.recorder, x.billing, x.reviewer, launch=launch)
    audit_round(folder)
    review, _, _ = c.review_request(state, folder, x.trust)
    with pytest.raises(ValueError):
        c.finish(x.trust, folder, sign_document(x.issuer, review, hash_field=c.REVIEW_HASH))
    good = sign_document(x.reviewer, review, hash_field=c.REVIEW_HASH)
    with (folder / "run-0.jsonl").open("ab") as archive_file:
        archive_file.write(b"torn")
    with pytest.raises(ValueError, match="torn"):
        c.finish(x.trust, folder, good)
    assert c.status(x.trust) == state


@pytest.mark.parametrize("fault", ["unreviewed", "other_base", "other_settings", "other_protocol",
                                   "other_limits", "changed_report"])
def test_unverified_baseline_never_retires_or_charges_a_draw(contest, fault):
    from test_miner_champion_records import _resign
    from tools.miner_training import receipts

    inputs = cohort(contest, "settings")
    lock, folder = inputs[-2:]
    path = folder / "baseline.json"
    if fault == "changed_report":
        (folder / "evidence" / lock["baseline"]["evidence"]).write_bytes(b"different comparison")
    else:
        signer = contest.issuer if fault == "unreviewed" else contest.reviewer
        changes = dict(unreviewed={}, other_base=dict(base="unmeasured"),
                       other_limits=dict(limits=dict(tokens=126, wall_ms=125)),
                       other_settings=dict(settings={lane: canonical(lane) for lane in ("decision", "chat", "auto")}),
                       other_protocol=dict(protocol=canonical("old")))[fault]
        _resign(path, signer, receipts.BASELINE_HASH, **changes)
    with pytest.raises(ValueError):
        c.begin(contest.trust, *inputs)
    with c.ledger(contest.trust) as (db, state):
        assert state["stage"] == "ready"
        assert db.execute("SELECT COUNT(*) FROM retired").fetchone()[0] == 0
        assert db.execute("SELECT COUNT(*) FROM used").fetchone()[0] == 0


def test_power_report_cannot_follow_a_changed_source_review(contest):
    from test_miner_champion_records import _resign, original

    slate, pool, holdout, lock, records = cohort(contest, "rereview")
    review = dict(lock["baseline"]["pool_review"], evidence=original(records, b"revised key review"))
    _resign(records / "baseline.json", contest.reviewer, receipts.BASELINE_HASH, pool_review=review)
    with c.ledger(contest.trust) as (db, state):
        with pytest.raises(ValueError, match="power design"):
            c.request(db, state, contest.trust, slate, pool, holdout, records)


def test_signed_calibration_matches_exact_design_and_winner(contest):
    from test_miner_champion_records import _resign, original

    slate, pool, holdout, lock, folder = cohort(contest, "scope")
    data = (folder / "evidence" / lock["baseline"]["evidence"]).read_bytes()
    report = json.loads(data)
    design = report["power"]["design"]
    changes = dict(protocol=canonical("unrelated"), reference=canonical("other schema"), parent=canonical("parent"),
                   mode="action_probe", hardware=canonical("different"), cohort=True,
                   build=canonical("old"), discovery_families=16, confirmation_families=FINAL_FAMILIES+1,
                   pool_review=canonical("reused"), power_plan=canonical("unregistered"),
                   base="another model", limits=dict(tokens=1024, wall_ms=125), readers={},
                   settings=dict(design["settings"], auto=canonical("old fallback")))
    assert changes.keys() == design.keys()
    with c.ledger(contest.trust) as (db, state):
        def reject(modified, reason):
            _resign(folder / "baseline.json", contest.reviewer, receipts.BASELINE_HASH,
                    evidence=original(folder, json.dumps(modified).encode()))
            with pytest.raises(ValueError, match=reason):
                c.request(db, state, contest.trust, slate, pool, holdout, folder)

        for name, value in changes.items():
            power = dict(report["power"], design={**design, name: value})
            reject(dict(report, power=power), "wrong power design")
        for key in ("settings", "base"):
            reject(dict(report, best={**report["best"], key: changes[key]}), "best untrained control")
        rows = report["power"]["scenarios"]
        reject(dict(report, power=dict(report["power"], scenarios=[
            *rows, dict(rows[0], scenario=canonical("added later"))])), "changed power plan")
        rows[0]["outcomes"].update(none=949, quality=51)
        reject(report, "family-wise")
        rows[0]["outcomes"].update(none=1000, quality=0)
        rows[1]["outcomes"].update(none=201, quality=799)
        reject(report, "insufficient full-round power")
        assert not db.execute("SELECT 1 FROM retired").fetchone()
        assert not db.execute("SELECT 1 FROM used").fetchone()


def test_discovery_quote_requires_current_calibration(contest):
    from test_miner_champion_records import funding_info

    slate, _, _, lock, records = cohort(contest, "quote")
    offer = slate["offers"][0]
    info = funding_info(records, offer, canonical(lock), 192, "discovery")
    (records / "evidence" / lock["baseline"]["evidence"]).write_bytes(b"other study")
    with pytest.raises(ValueError, match="original"):
        c.quote(contest.trust, offer, info, slate=slate, lock=lock, records=records)


def test_signed_baseline_requires_a_power_report_before_draw(contest):
    from test_miner_champion_records import _resign, original

    slate, pool, holdout, _, records = cohort(contest, "unpowered")
    raw = b'{"notes":"sales power below target and no null study"}'
    _resign(records / "baseline.json", contest.reviewer, receipts.BASELINE_HASH,
            evidence=original(records, raw))
    with c.ledger(contest.trust) as (db, state):
        with pytest.raises(ValueError, match="power"):
            c.request(db, state, contest.trust, slate, pool, holdout, records)
        assert not db.execute("SELECT 1 FROM retired").fetchone()
        assert not db.execute("SELECT 1 FROM used").fetchone()


@pytest.mark.parametrize("stage", ["discovery", "confirmation"])
def test_issuer_cannot_lock_a_different_valid_pool_after_independent_review(contest, stage):
    slate, pool, holdout, _, records = cohort(contest, "reviewed")
    if stage == "discovery":
        pool = fixture_pool(sponsor.FAMILIES, "other discovery")
    else:
        holdout = fixture_pool(contest.policy["families"], "other confirmation")
    with c.ledger(contest.trust) as (db, state):
        with pytest.raises(ValueError, match="unreviewed pool"):
            c.request(db, state, contest.trust, slate, pool, holdout, records)
        assert db.execute("SELECT COUNT(*) FROM retired").fetchone()[0] == 0
        assert db.execute("SELECT COUNT(*) FROM used").fetchone()[0] == 0


def reviewed_request(x, inputs, sources):
    from test_miner_champion_records import _resign, original

    slate, pool, holdout, lock, folder = inputs
    review = dict(lock["baseline"]["pool_review"], confirmation=canonical(holdout))
    if sources is None:
        del review["sources"]
    else:
        review["sources"] = original(folder, json.dumps(sources, sort_keys=True).encode())
    # The synthetic reviewer also binds the unchanged trial results to the new private source review.
    report = json.loads((folder / "evidence" / lock["baseline"]["evidence"]).read_bytes())
    report["power"]["design"]["pool_review"] = canonical(review)
    _resign(folder / "baseline.json", x.reviewer, receipts.BASELINE_HASH, pool_review=review,
            evidence=original(folder, json.dumps(report).encode()))
    with c.ledger(x.trust) as (db, state):
        return c.request(db, state, x.trust, slate, pool, holdout, folder)


@pytest.mark.parametrize("fault,reason", [
    ("absent", "sources"), ("missing", "incomplete source map"), ("extra", "incomplete source map"),
    ("empty", "unknown source"), ("malformed", "expected sha256"), ("incomplete", "decision_group"),
    ("event", "repeated source unit"), ("decision_group", "repeated source unit"),
    ("seller", "shared source"), ("account", "shared source"),
    ("scenario_source", "shared source"), ("template_family", "shared source"),
])
def test_lock_requires_disjoint_reviewed_sources(contest, fault, reason):
    inputs = cohort(contest, "separation")
    sources = source_map(inputs[1], inputs[2])
    a, b = sorted({row["family"] for row in inputs[1].values()})[:2]
    holdout = next(iter(inputs[2].values()))["family"]
    if fault == "absent":
        sources = None
    elif fault == "missing":
        del sources["confirmation"][holdout]
    elif fault == "extra":
        sources["discovery"][canonical("unreviewed")] = sources["discovery"][a]
    elif fault == "empty":
        sources["discovery"][a]["account"] = "0" * 64
    elif fault == "malformed":
        sources["discovery"][b]["event"] = "no original"
    elif fault == "incomplete":
        del sources["discovery"][a]["decision_group"]
    elif fault in ("event", "decision_group"):
        sources["discovery"][b][fault] = sources["discovery"][a][fault]
    else:
        sources["confirmation"][holdout][fault] = sources["discovery"][a][fault]
    with pytest.raises(ValueError, match=reason):
        reviewed_request(contest, inputs, sources)
    with c.ledger(contest.trust) as (db, state):
        assert state["stage"] == "ready"
        for table in ("used", "retired", "champion_registry"):
            assert db.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0] == 0


@pytest.mark.parametrize("other", ["training", "red_team", "excluded"])
def test_lock_excludes_non_scoring_material(contest, other):
    inputs = cohort(contest, "private")
    sources = source_map(inputs[1], inputs[2])
    key = next(iter(sources["confirmation"]))
    for field, pin in sources["confirmation"][key].items():
        row = {k: canonical(["separate", k]) for k in sources["confirmation"][key]}
        row[field] = pin
        sources[other] = {canonical("held out"): row}
        with pytest.raises(ValueError, match="repeated source unit|shared source"):
            reviewed_request(contest, inputs, sources)
    del sources[other]
    with pytest.raises(ValueError, match=other):
        reviewed_request(contest, inputs, sources)


def test_shared_seller_with_independent_events_in_one_split(contest):
    inputs = cohort(contest, "distinct")
    sources = source_map(inputs[1], inputs[2])
    first, second = sorted({r["family"] for r in inputs[1].values()})[:2]
    sources["discovery"][first]["seller"] = sources["discovery"][second]["seller"]
    request = reviewed_request(contest, inputs, sources)
    assert sources["discovery"][first]["seller"] not in json.dumps(request)
    assert request["baseline"]["pool_review"]["sources"] != inputs[3]["baseline"]["pool_review"]["sources"]


def test_unexposed_confirmation_stays_available_only_in_its_original_split(contest):
    from test_miner_champion_records import settle

    x = contest
    initial = cohort(x, "private")
    sources = source_map(initial[1], initial[2])
    state = c.begin(x.trust, *initial)
    settle(initial[-1] / state["plan"]["entries"][0]["adapter"], x.recorder, x.billing, {})
    stop = sign_document(x.issuer, sponsor.unsigned(
        dict(previous=canonical(state), incident=canonical("cancel")), c.STOP_HASH), hash_field=c.STOP_HASH)
    closed = c.cancel(x.trust, stop, initial[-1])
    later = cohort(x, "next")
    fresh = source_map(later[1], later[2])
    hidden, context = next(iter(sources["confirmation"].items()))
    target = next(iter(fresh["discovery"]))
    for field in context:
        changed = dict(fresh["discovery"][target], **{field: context[field]})
        with pytest.raises(ValueError, match="previously registered source"):
            reviewed_request(x, later, {**fresh, "discovery": {**fresh["discovery"], target: changed}})
    with pytest.raises(ValueError, match="previously registered source"):
        reviewed_request(x, later, {**fresh, "training": {hidden: context}})
    # Sealed tasks may return unchanged, including contexts shared by fresh families.
    same = (later[0], later[1], initial[2], *later[3:])
    reused = dict(fresh, confirmation=sources["confirmation"])
    assert reviewed_request(x, same, reused)["previous"] == canonical(closed)
    changes = dict(context, event=canonical("switched event"))
    with pytest.raises(ValueError, match="previously registered source"):
        reviewed_request(x, same, {**reused, "confirmation": {**reused["confirmation"], hidden: changes}})
    assert c.status(x.trust) == closed


def test_cancelled_draw_still_excludes_relabelled_sources(contest, monkeypatch):
    import test_miner_champion_records as records

    x = contest
    training = {k: canonical(["training", k]) for k in ("event", "decision_group", "seller",
                                                        "account", "scenario_source", "template_family")}

    def with_training(pool, holdout):
        return dict(source_map(pool, holdout), training={canonical("known"): training})

    with monkeypatch.context() as patch:
        patch.setattr(records, "source_map", with_training)
        initial = cohort(x, "prior")
    state = c.begin(x.trust, *initial)
    first = next(iter(state["plan"]["cases"].values()))["family"]
    source = source_map(initial[1], initial[2])["discovery"][first]
    records.settle(initial[-1] / state["plan"]["entries"][0]["adapter"], x.recorder, x.billing, {})
    stop = sign_document(x.issuer, sponsor.unsigned(
        dict(previous=canonical(state), incident=canonical("stopped")), c.STOP_HASH), hash_field=c.STOP_HASH)
    closed = c.cancel(x.trust, stop, initial[-1])
    with monkeypatch.context() as patch:
        patch.setattr(records, "source_map", with_training)
        later = cohort(x, "rewritten")
    sources = with_training(later[1], later[2])
    with pytest.raises(ValueError, match="missing non-scoring inventory"):
        reviewed_request(x, later, dict(sources, training={}))
    for stage, previous, keys in ((1, source, ("event", "decision_group")), (2, source, tuple(source)),
                                  (1, training, tuple(training)), (2, training, tuple(training))):
        fresh = next(iter(later[stage].values()))["family"]
        for key in keys:
            split = "discovery" if stage == 1 else "confirmation"
            modified = dict(sources[split][fresh], **{key: previous[key]})
            altered = dict(sources)
            altered[split] = {**sources[split], fresh: modified}
            with pytest.raises(ValueError, match="previously registered source|shared source"):
                reviewed_request(x, later, altered)
            assert c.status(x.trust) == closed
    assert reviewed_request(x, later, sources)["previous"] == canonical(closed)


@pytest.mark.parametrize("fault", ["mode", "calibration", "report"])
def test_pool_review_needs_matching_scope_and_separate_original(contest, fault):
    from test_miner_champion_records import _resign
    from tools.miner_training import receipts

    slate, pool, holdout, lock, folder = cohort(contest, "source")
    review = lock["baseline"]["pool_review"].copy()
    if fault == "report":
        (folder / "evidence" / review["evidence"]).write_bytes(b"other source review")
    else:
        if fault == "mode":
            review["mode"] = "action_probe"
        else:
            review["evidence"] = lock["baseline"]["evidence"]
        _resign(folder / "baseline.json", contest.reviewer, receipts.BASELINE_HASH, pool_review=review)
    reason = {"mode": "unreviewed pool", "calibration": "separate pool review", "report": "original"}[fault]
    with c.ledger(contest.trust) as (db, state):
        with pytest.raises(ValueError, match=reason):
            c.request(db, state, contest.trust, slate, pool, holdout, folder)


@pytest.mark.parametrize("kind", ["calibration", "pool_review", "sources"])
def test_confirmation_needs_the_original_baseline_report(contest, kind):
    state = screen_round(contest, "original", ["quality"])
    folder, review = closing_request(contest, state, "quality")
    report = state["baseline"] if kind == "calibration" else state["baseline"]["pool_review"]
    key = "sources" if kind == "sources" else "evidence"
    (folder / "evidence" / report[key]).write_bytes(b"changed")
    with pytest.raises(ValueError, match="original"):
        c.finish(contest.trust, folder, review)
    assert c.status(contest.trust) == state


def test_holdout_preflight_and_wrong_incumbent(contest):
    x = contest
    slate, pool, holdout, lock, folder = cohort(x, "one")
    with pytest.raises(ValueError, match="overlapping"):
        c.begin(x.trust, slate, pool, pool, lock, folder)
    with pytest.raises(ValueError, match="incumbent"):
        c.begin(x.trust, dict(slate, parent=canonical("wrong")), pool, holdout, lock, folder)
    state = c.begin(x.trust, slate, pool, holdout, lock, folder)
    assert state["stage"] == "discovery"
    register_launch(x, folder / slate["entries"][0]["adapter"])
    c.main(["entrant", slate["entries"][0]["adapter"], str(x.root / "entrant")])
    assert read(x.root / "entrant") == c.entrant(state, 0)
    with pytest.raises(ValueError, match="mode"):
        c.nominate(x.trust, {}, None, None, None, None)
    with pytest.raises((OSError, ValueError)):
        c.compare(x.trust, x.root)
    assert c.status(x.trust) == state


def test_promising_discovery_never_counts_as_confirmation(contest):
    state = screen_round(contest, "small", ["four_sales", "tokens"])
    assert state["stage"] == "confirmation"
    assert state["finalist"] == canonical(["small", 0])
    assert state["standings"][0]["holm_p"]["quality"] > .05
    result = closing(contest, state, "four_sales")
    assert result["review"]["result"]["qualifies"]["quality"]
    assert result["stage"] == "retained" and result["claims"] == []


def test_faster_contender_can_beat_a_smaller_time_gain(contest):
    result = screen_round(contest, "speed", ["wall_ms", "faster"])
    assert result["stage"] == "confirmation"
    assert result["finalist"] == canonical(["speed", 1])
    slow, fast = result["standings"]
    assert fast["savings_bps"] > slow["savings_bps"] >= 2000


def test_unfunded_entrant_cannot_burn_discovery_cases(contest):
    inputs = cohort(contest, "unfunded", 2)
    folder = inputs[-1] / inputs[0]["entries"][1]["adapter"]
    proof = folder / "reservation.json"
    proof.rename(folder / "pending")
    with pytest.raises(ValueError):
        c.begin(contest.trust, *inputs)
    with c.ledger(contest.trust) as (db, state):
        assert state["stage"] == "ready"
        assert db.execute("SELECT COUNT(*) FROM retired").fetchone()[0] == 0
        assert db.execute("SELECT COUNT(*) FROM used").fetchone()[0] == 0
    (folder / "pending").rename(proof)
    assert c.begin(contest.trust, *inputs)["stage"] == "discovery"


def test_nominated_finalist_needs_new_prepaid_holdout(contest):
    slate, pool, holdout, lock, folder = cohort(contest, "separate")
    draw = c.begin(contest.trust, slate, pool, holdout, lock, folder)
    first = c.entrant(draw, 0)
    path = folder / first["finalist"]
    launch = register_launch(contest, path)
    archive(path, first, contest.recorder, contest.billing, contest.reviewer, launch=launch)
    state = c.compare(contest.trust, folder)
    assert state["stage"] == "nominated" and not state["plan"]["cases"]

    from test_miner_champion_records import funding_info

    fresh = folder / "confirmation"
    info = funding_info(fresh, state["offer"], canonical(state), contest.policy["families"] * 6, "confirmation")
    transfer_sources(folder, fresh)
    assert c.quote(contest.trust, state["offer"], info, records=fresh)["stage"] == "confirmation"
    (fresh / "evidence" / state["baseline"]["evidence"]).write_bytes(b"other study")
    with pytest.raises(ValueError, match="original"):
        c.quote(contest.trust, state["offer"], info, records=fresh)
    with pytest.raises(ValueError, match="wrong funding scope"):
        c.confirm_draw(contest.trust, holdout, path)
    with c.ledger(contest.trust) as (db, live):
        assert live == state
        # Twelve cases, one family, four inputs and two contexts (each exact and normalized).
        retired = {row[0] for row in db.execute("SELECT id FROM retired")}
        expected = c.identifiers(pool, pool)
        assert len(expected) == sponsor.FAMILIES * 25 and expected <= retired
        assert retired == expected
        assert db.execute("SELECT COUNT(*) FROM champion_registry").fetchone()[0] == (
            sponsor.FAMILIES + contest.policy["families"]) * 7
        assert pool.keys() <= retired and holdout.keys().isdisjoint(retired)
    wrong = folder / "wrong"
    prepay(wrong, contest.billing, state["offer"], slate["protocol"], canonical(state),
           contest.policy["families"] * 6, "confirmation", issuer=contest.issuer, payer=canonical("other payer"))
    with pytest.raises(ValueError, match="changed funding account"):
        c.confirm_draw(contest.trust, holdout, wrong)
    assert c.status(contest.trust) == state


def test_receipts_only_report_the_owner_after_closure(contest, capsys):
    from lab_arena.signing import signing_key_document
    from tools.miner_training import participant

    x = contest
    state = screen_round(x, "statement", ["wall_ms", "quality"])
    with c.ledger(x.trust) as (db, _):
        first = json.loads(db.execute("SELECT record FROM champion_events ORDER BY rowid LIMIT 1").fetchone()[0])
    losing, winning = first["offers"]
    with pytest.raises(ValueError, match="still open"):
        c.statement(x.trust, winning, canonical(state))
    outcome = closing(x, state, "quality")
    capsys.readouterr()
    loser = c.statement(x.trust, losing, canonical(outcome))
    assert loser["outcome"] == "not_nominated"
    assert [line["stage"] for line in loser["balances"]] == ["discovery"]
    write(x.root / "key", signing_key_document(x.reviewer.public_key_der))
    write(x.root / "winner", winning)
    write(x.root / "other", losing)
    screen_round(x, "later", ["none"])
    c.main(["statement", str(x.root / "winner"), str(x.root / "1" / "result"), str(x.root / "export")])
    doc = read(x.root / "export")
    assert "cases" not in doc and "plan" not in doc and "standings" not in doc
    assert all(o["sealed"]["hotkey"] not in json.dumps(doc) for o in first["offers"])
    write(x.root / "verified", sign_document(x.reviewer, doc, hash_field=c.STATEMENT_HASH))
    capsys.readouterr()
    args = ["verify", str(x.root / "verified"), str(x.root / "winner"), str(x.root / "key"),
            "--key-hash", x.reviewer.public_key_hash]
    assert participant.main(args) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["claims"] == ["quality"] and report["outcome"] == "champion" and report["round"] == 1
    assert [row["stage"] for row in report["balances"]] == ["discovery", "confirmation"]
    assert report["balances"][0]["billed_micros"] == 1152
    assert report["balances"][0]["refunded_micros"] == 348
    assert participant.main([*args[:-1], x.issuer.public_key_hash]) == 2
    args[2] = str(x.root / "other")
    assert participant.main(args) == 2


def test_time_for_work_rechecked_before_draw_launch_and_export(contest):
    x = contest
    inputs = cohort(x, "time")
    records = inputs[-1]
    entry = inputs[0]["entries"][0]["adapter"]
    folder = records / entry
    terms = read(folder / "reservation.json")
    # 144s of timed jobs, 160 review batches, 30s setup and up to 600s to start.
    start = terms["expires"] - 934
    initial = c.time.now
    c.time.now = start + 1
    with pytest.raises(ValueError, match="inactive funding"):
        c.begin(x.trust, *inputs)
    c.time.now = initial
    state = c.begin(x.trust, *inputs)
    c.time.now = start + 1
    with pytest.raises(ValueError, match="inactive funding"):
        c.launch_request(x.trust, folder, access.launch(fixture_chain(), state["assignment"]))
    c.time.now = start
    register_launch(x, folder)
    c.time.now += 1
    target = x.root / "too-late"
    with pytest.raises(ValueError, match="inactive funding"):
        c.main(["entrant", entry, str(target)])
    assert not target.exists()


def test_approval_is_limited_to_one_stage_and_frozen_cap(contest, monkeypatch, capsys):
    import bittensor_wallet
    from tools.miner_training import participant, receipts

    x = contest
    slate, pool, holdout, lock, records = cohort(x, "approval")
    offer = slate["offers"][0]
    folder = records / slate["entries"][0]["adapter"]
    document = read(folder / "reservation.json")
    terms = {k: document[k] for k in receipts.QUOTE_FIELDS.split()}
    info = {k: terms[k] for k in ("budget", "prepaid_micros", "deposit", "claim", "payer_id", "hard_cap", "issued", "expires")}
    from lab_arena.signing import signing_key_document
    unsigned = c.quote(x.trust, offer, info, slate=slate, lock=lock, records=records)
    assert unsigned == sponsor.unsigned(terms, receipts.QUOTE_HASH)
    write(folder / "terms", sign_document(x.issuer, unsigned, hash_field=receipts.QUOTE_HASH))
    write(folder / "unsigned", unsigned)
    write(folder / "issuer", signing_key_document(x.issuer.public_key_der))
    write(folder / "offer", offer)
    inputs = [str(folder / "terms"), str(folder / "offer"), "--issuer-key", str(folder / "issuer"),
              "--issuer-pin", x.issuer.public_key_hash]
    assert participant.main(["quote", str(folder / "unsigned"), *inputs[1:]]) == 2
    assert participant.main(["quote", *inputs[:-1], x.billing.public_key_hash]) == 2
    assert participant.main(["quote", *inputs]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["attempts"] == 1152 and report["stage"] == "discovery"
    assert report["reads"] == 1792 and report["disputes"] == 768
    assert report["required_micros"] == 1500 and report["required_seconds"] == 934
    assert report["handoff_by"] == terms["expires"] - 934
    assert report["budget"] == terms["budget"] and report["workload"] == "workflows"
    assert all(report[k] == terms[k] for k in ("payer_id", "deposit", "claim", "hard_cap", "head", "issued"))
    approved = folder / "approval"
    args = ["consent", *inputs, str(approved), "--wallet", "miner", "--hotkey", "dev",
            "--approve-sha256", report["quote_sha256"], "--max-micros"]
    monkeypatch.setattr(bittensor_wallet, "Wallet", lambda **_: pytest.fail("unapproved wallet access"))
    with monkeypatch.context() as clock:
        clock.setattr(receipts.time, "time", lambda: report["handoff_by"])
        with pytest.raises(ValueError, match="no time for approval"):
            c.quote(x.trust, offer, info, slate=slate, lock=lock, records=records)
        clock.setattr(receipts.time, "time", lambda: report["handoff_by"] + 1)
        assert participant.main([*args, "1500"]) == 2
        clock.setattr(receipts.time, "time", lambda: terms["expires"])
        assert participant.main([*args, "1500"]) == 2
    assert participant.main([*args, "1499"]) == 2
    assert participant.main([*args[:-2], canonical("other"), "--max-micros", "1500"]) == 2
    assert not approved.exists()
    monkeypatch.setattr(bittensor_wallet, "Wallet",
                        lambda **_: SimpleNamespace(hotkey=Keypair.create_from_uri("//Alice")))
    assert participant.main([*args, "1500"]) == 0
    approved_doc = sign_document(x.billing, read(approved), hash_field=receipts.RESERVE_HASH)
    (folder / "reservation.json").write_text(json.dumps(approved_doc))
    assert c.begin(x.trust, slate, pool, holdout, lock, records)["stage"] == "discovery"


def test_noncanonical_alias_of_same_signer_is_rejected():
    from leadpoet_canonical.chain_source_v2 import ss58_encode_account_id

    key = Keypair.create_from_uri("//Alice")
    alias = ss58_encode_account_id(key.public_key, ss58_format=2)
    protocol = canonical("round")
    sealed = dict(hotkey=alias, commitment=canonical("alias"))
    lease = sponsor.reservation(protocol, sealed, canonical("deposit"), 1500)
    message = sponsor.offer_message(protocol, sealed, lease)
    offer = dict(lease=lease, sealed=sealed, signature=key.sign(message.encode()).hex())
    with pytest.raises(ValueError, match="noncanonical"):
        sponsor.verify_offer(protocol, offer)


def test_each_entrant_needs_an_independent_payer(contest):
    slate, pool, holdout, lock, folder = cohort(contest, "funding", 2)
    first = read(folder / slate["entries"][0]["adapter"] / "reservation.json")
    prepay(folder / slate["entries"][1]["adapter"], contest.billing, slate["offers"][1],
           slate["protocol"], canonical(lock), 192, "discovery", issuer=contest.issuer, payer=first["payer_id"])
    with pytest.raises(ValueError, match="duplicate funding account"):
        c.begin(contest.trust, slate, pool, holdout, lock, folder)
    assert c.status(contest.trust)["stage"] == "ready"


def test_shared_blind_archive_can_cover_two_head_bound_grade_manifests(contest):
    archives = []
    inputs = cohort(contest, "cohort", 2)
    state = c.begin(contest.trust, *inputs)
    for i in range(2):
        plan = c.entrant(state, i)
        folder = inputs[-1] / plan["finalist"]
        launch = register_launch(contest, folder)
        archive(folder, plan, contest.recorder, contest.billing, contest.reviewer, launch=launch)
        grades = read(folder / "grades.json")
        records = read(folder / "evidence" / grades["evidence"])
        assert records["reader-a"]["head"] == canonical(plan)
        archives.append(records["reader-a"]["archive"])
    assert archives[0] == archives[1]
    assert c.compare(contest.trust, inputs[-1])["reason"] == "tie"



def test_cancel_must_return_the_whole_remaining_balance(contest):
    from test_miner_champion_records import _resign, abort
    from tools.miner_training import receipts

    x = contest
    head = screen_round(x, "cancel", ["quality"])
    folder = x.root / "1"
    stop = sponsor.unsigned(dict(previous=canonical(head), incident=canonical("job aborted")), c.STOP_HASH)
    signed = sign_document(x.issuer, stop, hash_field=c.STOP_HASH)
    launch = register_launch(x, folder)
    abort(folder, head, x.recorder, x.billing, overhead=7, launch=launch)
    bill = folder / "invoice.json"
    refund = read(bill)["refunded_micros"]
    _resign(bill, x.billing, receipts.BILL_HASH, refunded_micros=refund - 1)
    with pytest.raises(ValueError, match="inconsistent bill"):
        c.cancel(x.trust, signed, folder)
    assert c.status(x.trust) == head
    _resign(bill, x.billing, receipts.BILL_HASH, refunded_micros=refund)
    closed = c.cancel(x.trust, signed, folder)
    assert closed["champion"] == x.policy["genesis"]
    with c.ledger(x.trust) as (db, _):
        offer = json.loads(db.execute("SELECT record FROM champion_events ORDER BY rowid LIMIT 1").fetchone()[0])["offers"][0]
    summary = c.statement(x.trust, offer, canonical(closed))
    assert summary["outcome"] == "cancelled"
    assert summary["balances"][1]["billed_micros"] == 7
    assert summary["balances"][1]["refunded_micros"] == refund


def test_permission_inversion_fails_even_if_balanced(contest):
    slate, pool, holdout, _, records = cohort(contest, "swapped")
    for case in pool.values():
        case["permitted"] = not case["permitted"]
    with c.ledger(contest.trust) as (db, state):
        with pytest.raises(ValueError, match="unbound workflow metadata"):
            c.request(db, state, contest.trust, slate, pool, holdout, records)


def test_relabeling_a_discovery_input_cannot_move_it_into_confirmation(contest):
    slate, pool, holdout, _, records = cohort(contest, "copied")
    source = next(iter(pool.values()))
    key = next(k for k, case in holdout.items() if case["permitted"] == source["permitted"])
    changed = dict(holdout.pop(key), input_sha256=source["input_sha256"],
                   normalized_input_sha256=source["normalized_input_sha256"])
    holdout[canonical(changed)] = changed
    with c.ledger(contest.trust) as (db, state):
        with pytest.raises(ValueError, match="overlapping confirmation pool"):
            c.request(db, state, contest.trust, slate, pool, holdout, records)


def test_normalized_discovery_input_cannot_enter_confirmation(contest):
    slate, pool, holdout, _, records = cohort(contest, "normalized")
    source = next(iter(pool.values()))
    key = next(k for k, case in holdout.items() if case["permitted"] == source["permitted"])
    changed = dict(holdout.pop(key), normalized_input_sha256=source["normalized_input_sha256"])
    holdout[canonical(changed)] = changed
    with c.ledger(contest.trust) as (db, state):
        with pytest.raises(ValueError, match="overlapping confirmation pool"):
            c.request(db, state, contest.trust, slate, pool, holdout, records)


def test_efficiency_ranks_gains_above_small_sales_noise():
    def report(name, signals, net, savings):
        return dict(adapter=name, disposition="independent_review", signals=signals,
                    worst_net_gain=net, sum_net_gain=4 * net, worst_route_gain=0, savings_bps=savings)

    faster = report("fast", ["wall_ms"], 0, 4500)
    little = report("minor", ["wall_ms"], 1, 2200)
    sales = report("sales", ["quality"], 4, 0)
    assert c.results.shortlist("plan", [little, faster])["review"] == "fast"
    assert c.results.shortlist("plan", [faster, little, sales])["review"] == "sales"


@pytest.mark.parametrize("changes,reason", [
    ({"stake": 74999.99}, "below_minimum"),
    ({"permit": False}, "validator_required"),
    ({"network": "test"}, "wrong chain"),
])
def test_validator_must_qualify_for_new_scoring_work(contest, changes, reason):
    with pytest.raises(ValueError, match=reason):
        assignment(contest.issuer, "discovery", canonical("lock"), **changes)


@pytest.mark.parametrize("changes,reason", [
    ({"names": ("Eve", "Bob", "George", "Charlie")}, "unregistered miner"),
    ({"owners": ("Ferdie", "Eve", "Frank", "Ferdie")}, "own miner"),
    ({"owners": ("Dave", "Dave", "Frank", "Ferdie")}, "duplicate miner owner"),
])
def test_ineligible_assignment_cannot_draw_or_consume_payment(contest, changes, reason):
    slate, pool, holdout, lock, records = cohort(contest, "stake", 2)
    path = records / "assignment.json"
    original = path.read_bytes()
    invalid = assignment(contest.issuer, "discovery", canonical(lock), **changes)
    path.write_text(json.dumps(invalid))
    with pytest.raises(ValueError, match=reason):
        c.begin(contest.trust, slate, pool, holdout, lock, records)
    with c.ledger(contest.trust) as (db, state):
        assert state["stage"] == "ready"
        assert db.execute("SELECT COUNT(*) FROM used").fetchone()[0] == 0
        assert db.execute("SELECT COUNT(*) FROM retired").fetchone()[0] == 0
    path.write_bytes(original)
    assert c.begin(contest.trust, slate, pool, holdout, lock, records)["assignment"]["block"] == 100


def test_assignment_rejects_expired_unaccepted_or_wrong_stage_proofs(contest, monkeypatch):
    from test_miner_champion_records import _resign
    from tools.miner_training import access

    slate, pool, holdout, lock, records = cohort(contest, "access")
    path = records / "assignment.json"
    doc = read(path)
    args = "discovery", canonical(lock), slate["offers"]
    with monkeypatch.context() as clock:
        clock.setattr(access.time, "time", lambda: doc["issued"] + custody.FRESH_SECONDS)
        with pytest.raises(ValueError, match="stale"):
            access.verify(doc, contest.trust, *args)
    with pytest.raises(ValueError, match="wrong assignment"):
        access.verify(doc, contest.trust, "confirmation", canonical(lock), slate["offers"])
    with pytest.raises(ValueError, match="wrong assignment"):
        access.verify(doc, contest.trust, "discovery", canonical("unrelated"), slate["offers"])
    with pytest.raises(ValueError, match="prior miner conflict"):
        access.verify(doc, contest.trust, *args, prior_owners={doc["validator"]: "other"})
    bad = _resign(path, contest.issuer, access.ASSIGNMENT_HASH, acceptance="00" * 64)
    with pytest.raises(ValueError, match="invalid validator acceptance"):
        access.verify(bad, contest.trust, *args)


def test_cancel_rejects_unregistered_launched_work(contest):
    from test_miner_champion_records import abort

    x = contest
    inputs = cohort(x, "unregistered")
    state = c.begin(x.trust, *inputs)
    scope = c.entrant(state, 0)
    folder = inputs[-1] / scope["finalist"]
    abort(folder, scope, x.recorder, x.billing, overhead=1)
    stop = sponsor.unsigned(dict(previous=canonical(state), incident=canonical("incident")), c.STOP_HASH)
    stop = sign_document(x.issuer, stop, hash_field=c.STOP_HASH)
    with pytest.raises(ValueError):
        c.cancel(x.trust, stop, inputs[-1])


def test_registered_launch_cannot_be_hidden_and_survives_cancellation(contest):
    from test_miner_champion_records import abort, settle

    x = contest
    inputs = cohort(x, "registered")
    state = c.begin(x.trust, *inputs)
    scope = c.entrant(state, 0)
    folder = inputs[-1] / scope["finalist"]
    observation = register_launch(x, folder)
    doc = c.launch_status(x.trust, scope["reservation"])
    assert doc["launch"] == observation
    with pytest.raises(ValueError, match="already registered"):
        c.launch(x.trust, folder, doc["certificate"])
    stop = sign_document(x.issuer, sponsor.unsigned(
        dict(previous=canonical(state), incident=canonical("incident")), c.STOP_HASH), hash_field=c.STOP_HASH)
    settle(folder, x.recorder, x.billing, {})
    with pytest.raises(ValueError, match="registered launch"):
        c.cancel(x.trust, stop, inputs[-1])
    assert c.status(x.trust) == state
    abort(folder, scope, x.recorder, x.billing, overhead=1, launch=observation)
    isolation = folder / "evidence" / observation["worker"]["isolation"]
    original = isolation.read_bytes()
    isolation.write_bytes(b"other host")
    with pytest.raises(ValueError, match="original"):
        c.cancel(x.trust, stop, inputs[-1])
    assert c.status(x.trust) == state
    isolation.write_bytes(original)
    assert c.cancel(x.trust, stop, inputs[-1])["stage"] == "cancelled"
    assert c.launch_status(x.trust, scope["reservation"]) == doc


def test_launch_is_single_writer_and_requires_custody_signature(contest):
    x = contest
    inputs = cohort(x, "launch-race")
    state = c.begin(x.trust, *inputs)
    folder = inputs[-1] / state["plan"]["entries"][0]["adapter"]
    observation = access.launch(fixture_chain(), state["assignment"], worker=worker(folder))
    request = c.launch_request(x.trust, folder, observation)
    with pytest.raises(ValueError):
        c.launch(x.trust, folder, sign_document(x.issuer, request, hash_field=c.LAUNCH_HASH))
    signed = sign_document(x.recorder, request, hash_field=c.LAUNCH_HASH)

    def register(_):
        try:
            c.launch(x.trust, folder, signed)
            return "registered"
        except ValueError as exc:
            assert "already registered" in str(exc) or "ledger busy" in str(exc)
            return "blocked"

    with ThreadPoolExecutor(max_workers=2) as pool:
        assert sorted(pool.map(register, range(2))) == ["blocked", "registered"]


def test_projection_rechecks_stored_launch_signature(contest):
    inputs = cohort(contest, "damaged-launch")
    state = c.begin(contest.trust, *inputs)
    scope = c.entrant(state, 0)
    register_launch(contest, inputs[-1] / scope["finalist"])
    doc = c.launch_status(contest.trust, scope["reservation"])
    doc["certificate"]["signature"] = {}
    with c.ledger(contest.trust) as (db, _):
        db.execute("UPDATE champion_launches SET record=?", (json.dumps(doc),))
    out = contest.root / "projection"
    with pytest.raises(ValueError):
        c.main(["entrant", scope["finalist"], str(out)])
    assert not out.exists()


def test_registration_cannot_retroactively_clear_a_capture(contest):
    inputs = cohort(contest, "backdated")
    state = c.begin(contest.trust, *inputs)
    scope = c.entrant(state, 0)
    folder = inputs[-1] / scope["finalist"]
    unregistered = access.launch(fixture_chain(), state["assignment"], worker=worker(folder))
    archive(folder, scope, contest.recorder, contest.billing, contest.reviewer, launch=unregistered)
    request = c.launch_request(contest.trust, folder, unregistered)
    c.launch(contest.trust, folder, sign_document(contest.recorder, request, hash_field=c.LAUNCH_HASH))
    with pytest.raises(ValueError, match="registered launch|registration"):
        c.compare(contest.trust, inputs[-1])
    assert c.status(contest.trust) == state


@pytest.mark.parametrize("finished", [False, True])
def test_group_cancellation_preserves_completed_and_empty_jobs(contest, finished):
    from test_miner_champion_records import abort

    inputs = cohort(contest, "interrupted", 2)
    state = c.begin(contest.trust, *inputs)
    for index in range(2):
        scope = c.entrant(state, index)
        folder = inputs[-1] / scope["finalist"]
        observation = register_launch(contest, folder)
        if index == 0 and finished:
            archive(folder, scope, contest.recorder, contest.billing, contest.reviewer, launch=observation)
        else:
            abort(folder, scope, contest.recorder, contest.billing, launch=observation)
    stop = sign_document(contest.issuer, sponsor.unsigned(
        dict(previous=canonical(state), incident=canonical("interrupted")), c.STOP_HASH), hash_field=c.STOP_HASH)
    outcome = c.cancel(contest.trust, stop, inputs[-1])
    assert outcome["stage"] == "cancelled" and outcome["champion"] == state["champion"]
    assert sorted(b["billed_micros"] for b in outcome["settlements"].values()) == [0, 1152 if finished else 0]
    for offer in inputs[0]["offers"]:
        report = c.statement(contest.trust, offer, canonical(outcome))
        assert report["outcome"] == "cancelled" and len(report["balances"]) == 1


@pytest.mark.parametrize("expired", ["stake_check", "prepayment"])
def test_entrant_identity_export_requires_a_current_launch_and_budget(contest, monkeypatch, expired):
    from tools.miner_training import receipts

    inputs = cohort(contest, "late-export")
    state = c.begin(contest.trust, *inputs)
    scope = c.entrant(state, 0)
    folder = inputs[-1] / scope["finalist"]
    until = read(folder / "reservation.json")["expires"]
    if expired == "prepayment":
        monkeypatch.setattr(c.time, "time", lambda: until - 935)
    observation = register_launch(contest, folder)
    at = observation["issued"] + custody.FRESH_SECONDS if expired == "stake_check" else until
    monkeypatch.setattr(receipts.time, "time", lambda: at)
    output = contest.root / "late"
    with pytest.raises(ValueError, match="stale launch|inactive funding"):
        c.main(["entrant", scope["finalist"], str(output)])
    assert not output.exists()
    assert c.launch_status(contest.trust, scope["reservation"])["launch"] == observation


def test_sales_gains_lead_efficiency_signals_on_equal_minimum():
    first = dict(adapter="fast", disposition="independent_review", signals=["quality", "tokens", "wall_ms"],
                 worst_net_gain=6, sum_net_gain=24, worst_route_gain=0, savings_bps=3500)
    better = dict(first, adapter="sales", signals=["quality"], sum_net_gain=30, savings_bps=0)
    balanced = dict(better, adapter="balanced", worst_route_gain=1)
    for entries in ([first, better], [better, first]):
        assert c.results.shortlist("plan", entries)["review"] == "sales"
        assert c.results.shortlist("plan", [*entries, balanced])["review"] == "balanced"
    assert c.results.shortlist("plan", [first, dict(first, adapter="equal")])["review"] is None


def test_wrong_signed_job_limits_never_retire_the_draw(contest):
    x = contest
    inputs = cohort(x, "limits")
    slate, _, _, lock, root = inputs
    folder = root / slate["entries"][0]["adapter"]
    prepay(folder, x.billing, slate["offers"][0], slate["protocol"], canonical(lock),
           192, "discovery", issuer=x.issuer, limits=dict(tokens=126, wall_ms=125))
    with pytest.raises(ValueError, match="wrong funding scope"):
        c.begin(x.trust, *inputs)
    with c.ledger(x.trust) as (db, state):
        assert state["stage"] == "ready"
        assert db.execute("SELECT COUNT(*) FROM retired").fetchone()[0] == 0
        assert db.execute("SELECT COUNT(*) FROM used").fetchone()[0] == 0


def test_custodian_cannot_change_the_approved_limits_at_launch(contest):
    x = contest
    state = screen_round(x, "launch-limits", ["quality"])
    folder = x.root / str(state["round"])
    observation = access.launch(fixture_chain(), state["assignment"], worker=worker(folder))
    request = c.launch_request(x.trust, folder, observation)
    assert request["limits"] == state["baseline"]["limits"]
    body = {k: v for k, v in request.items() if k != c.LAUNCH_HASH}
    body["limits"]["wall_ms"] += 1
    changed = sign_document(x.recorder, sponsor.unsigned(body, c.LAUNCH_HASH), hash_field=c.LAUNCH_HASH)
    with pytest.raises(ValueError, match="wrong launch scope"):
        c.launch(x.trust, folder, changed)
    with c.ledger(x.trust) as (db, live):
        assert live == state
        assert c.registered_launch(db, x.trust, state["reservation"]) is None
