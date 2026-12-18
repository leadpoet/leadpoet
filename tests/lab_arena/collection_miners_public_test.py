import json

from fastapi.testclient import TestClient

from lab_arena.api import create_app
from lab_arena.service import ArenaService

HOTKEY = "5" + "A" * 47


def test_miners_route_scopes_and_validates_cursor():
    service = object.__new__(ArenaService)
    service.public_collection_miners = lambda after: {"miners": [], "next": after}
    with TestClient(create_app(service)) as client:
        response = client.get("/arena/v1/collection/miners")
        assert response.status_code == 200
        assert response.json() == {"miners": [], "next": None}
        assert client.get("/arena/v1/collection/miners", params={"after": HOTKEY}).json()["next"] == HOTKEY
        assert client.get("/arena/v1/collection/miners", params={"after": "../other"}).status_code == 422


def test_confirmed_pending_and_unavailable_are_distinct(tmp_path):
    from lab_arena.collection_contributors import public_page

    def save(path, value):
        path.write_text(json.dumps(value))
        path.chmod(0o600)
    def row(epochs):
        return dict(hotkey=HOTKEY, joined_at="2026-11-26T00:00:00Z", last_funded_at=None,
                    funded_runs=2, epochs=epochs, coldkey="private", funding_key="private")
    watch = tmp_path
    (watch / "settlements").mkdir()
    save(watch / "status.json", {"settlement": {"through": 8}})
    paid = {HOTKEY: {"quoted_microusd": 11000, "actual_rao": 9007199254740993}}
    receipt = {"schema": "leadpoet.collection.revealed_payment.v1", "result": "collection_recipients_observed",
               "quote_epoch": 8, "distribution_epoch": 9, "quotes_microusd": {HOTKEY: 11000},
               "burn_hotkey": "burn", "amounts": paid, "miner_emissions_rao": {HOTKEY: 9007199254740993}}
    save(watch / "settlements/8.json", receipt)
    def summary(epochs):
        return public_page([row(epochs)], watch)["miners"][0]
    assert summary({})["paid_alpha_rao"] == "0"
    confirmed = summary({"8": 11000})
    assert confirmed["payout_status"] == "confirmed"
    assert confirmed["paid_alpha_rao"] == "9007199254740993"
    assert set(confirmed) == {"hotkey","joined_at","last_funded_at","funded_runs","earned_quote_microusd","paid_alpha_rao","payout_status"}
    pending = summary({"8": 11000, "9": 3000})
    assert pending["paid_alpha_rao"] == confirmed["paid_alpha_rao"]
    assert pending["payout_status"] == "pending" and pending["earned_quote_microusd"] == "14000"
    for epochs in ({"7": 500}, {"8": 99}):
        bad = summary(epochs)
        assert bad["payout_status"] == "unavailable" and bad["paid_alpha_rao"] is None
    receipt["result"] = "inspect"
    save(watch / "settlements/6.json", {**receipt, "quote_epoch": 6, "distribution_epoch": 7})
    assert summary({"6": 11000})["paid_alpha_rao"] is None


def test_chart_uses_one_finalized_epoch_and_the_full_miner_pool(tmp_path):
    from hashlib import sha256
    from lab_arena.collection_contributors import public_page

    other = "5" + "B" * 47
    burn = "5" + "C" * 47
    (tmp_path / "settlements").mkdir()
    def write_file(path, obj):
        raw = json.dumps(obj).encode()
        path.write_bytes(raw)
        path.chmod(0o600)
        return sha256(raw).hexdigest()
    def latest():
        # The comparison is independent of the visible roster page.
        return public_page([], tmp_path)["latest_payout"]
    def publish(epoch, amounts, total, *, digest=None, result="collection_recipients_observed"):
        receipt = {
            "schema": "leadpoet.collection.revealed_payment.v1", "result": result,
            "quote_epoch": epoch, "distribution_epoch": epoch + 1, "closed_at": "2026-11-27T03:23:00Z",
            "burn_hotkey": burn, "total_miner_rao": total, "miner_emissions_rao": amounts,
            "quotes_microusd": {HOTKEY: 90, other: 10},
            "amounts": {k: {"quoted_microusd": q, "actual_rao": amounts[k]} for k, q in ((HOTKEY,90),(other,10))},
        }
        saved = write_file(tmp_path / "settlements" / f"{epoch}.json", receipt)
        write_file(tmp_path / "status.json", {"settlement": {"through": epoch + 3, "last_paid": {
            "quote_epoch": epoch, "distribution_epoch": epoch + 1, "result": result, "receipt_sha256": digest or saved}}})
    assert latest() == {"status": "unavailable"}
    write_file(tmp_path / "status.json", {"settlement": {"through": 100}})
    assert latest() == {"status": "none"}
    amounts = {burn: 999950, HOTKEY: 40, other: 10}
    publish(101, amounts, 1000000)
    assert latest() == {
        "status": "confirmed", "epoch": 102, "closed_at": "2026-11-27T03:23:00Z",
        "shares": {HOTKEY: 0.004, other: 0.001},
    }
    publish(102, amounts, 1000000, digest="0" * 64)
    assert latest() == {"status": "unavailable"}
    publish(103, amounts, 50)
    assert latest() == {"status": "unavailable"}
    publish(104, amounts, 1000000, result="inspect")
    assert latest() == {"status": "unavailable"}


def test_private_statement_binds_actual_payment_to_signed_quote(tmp_path, monkeypatch):
    from lab_arena import collection_intake as intake

    watch = tmp_path / ".local/share/leadpoet/collection/watch"
    (watch / "settlements").mkdir(parents=True)
    monkeypatch.setattr("pathlib.Path.home", lambda: tmp_path)
    def save(path, value):
        path.write_text(json.dumps(value))
        path.chmod(0o600)
    save(watch / "status.json", {"settlement": {"through": 24}})
    state = "sha256:" + "8" * 64
    block_hash = "0x" + "b" * 64
    other = "5" + "B" * 47
    raw_payment = 9_007_199_254_740_993
    quote = 11000
    rows = [{"epoch": e, "quote_microusd": quote, "target_microusd": None if e==26 else quote,
             "state_hash": state if e!=26 else None} for e in range(18,28)]
    valid = {
        "schema": "leadpoet.collection.revealed_payment.v1", "result": "collection_recipients_observed",
        "quotes_microusd": {HOTKEY:quote, other:10}, "burn_hotkey":"burn",
        "amounts": {HOTKEY:{"quoted_microusd":quote, "actual_rao":raw_payment, "actual_microusd_at_signed_price":10777},
                    other:{"quoted_microusd":10,"actual_rao":100, "actual_microusd_at_signed_price":10}},
        "state_hash":state, "boundary":1_234_567, "block_hash":block_hash, "event_index":17,
        "closed_at":"2026-12-02T12:34:56Z", "total_miner_rao":raw_payment+100, "miner_emissions_rao": {HOTKEY:raw_payment,other:100},
    }
    for epoch, changes in (
        (18, {"total_miner_rao":raw_payment+99}), (27, {}), (19, {}), (20, {"state_hash": "sha256:"+"c"*64}), (21, {"result":"inspect"}),
        (22, {"supplier_targets_microusd":{HOTKEY:12}, "amounts":{**valid["amounts"], HOTKEY:{
            "quoted_microusd":quote,"actual_rao":None,"actual_microusd_at_signed_price":None}}}),
        (23, {"quotes_microusd":{HOTKEY:quote+1,other:10}}),
    ):
        save(watch / "settlements" / f"{epoch}.json", {**valid,"quote_epoch":epoch,"distribution_epoch":epoch+1,**changes})
    class DB:
        @staticmethod
        def rpc(name, params):
            if name == "collection_statement_v1":
                return {"jobs":[],"enrollments":[]}
            assert name=="collection_reward_statement_v1" and params=={"p_hotkey":HOTKEY}
            return rows
    values=intake.CollectionIntake(DB(), None, "live").statement(HOTKEY)["weight_targets"]
    assert values[0]["payment"] == {"status":"unavailable"}
    assert values[-1]["payment"]["status"] == "confirmed"
    assert values[1]["payment"] == {
        "status":"confirmed","distribution_epoch":20, "paid_alpha_rao":str(raw_payment),
        "marked_microusd_at_signed_price":10777,"block":1234567,"block_hash":block_hash,
        "event_index":17,"closed_at":"2026-12-02T12:34:56Z",
    }
    assert other not in json.dumps(values)
    assert [v["payment"]["status"] for v in values[2:-1]] == [
        "unavailable","unavailable","unavailable","unavailable","unavailable","pending_receipt","awaiting_signature",
    ]
    assert all("paid_alpha_rao" not in v["payment"] for v in values[2:-1])
    assert "payment" not in rows[0]  # Do not alter the original signed-state projection.


def test_real_inspection_remains_distinct_from_absent_proof_and_never_counts_as_a_lab_payment(tmp_path):
    from lab_arena.collection_contributors import public_page, statement_payments

    other = "5" + "B"*47
    state = "sha256:"+"3"*64
    target = {"epoch":63,"state_hash":state,"quote_microusd":50}
    (tmp_path/"settlements").mkdir()
    def write(path, value):
        path.write_text(json.dumps(value)); path.chmod(0o600)
    write(tmp_path/"status.json", {"settlement":{"through":65}})
    def read(epoch, **extra):
        native = {"schema":"leadpoet.collection.revealed_payment.v1", "result":"inspect", "quote_epoch":epoch,
                  "distribution_epoch":epoch+1, "quotes_microusd":{HOTKEY:50,other:2}, "state_hash":state,
                  "ambiguous_recipient_uids":[],"other_mechanism_miner_rao":{},"burn_hotkey":"burn",
                  "amounts":{HOTKEY:{"quoted_microusd":50,"actual_rao":10},other:{"quoted_microusd":2,"actual_rao":0}},
                  "miner_emissions_rao":{"burn":70,HOTKEY:10},"total_miner_rao":80,"closed_at":"2026-12-03T06:59:12Z",
                  "block_hash":"0x"+"4"*64,"boundary":9639756,"event_index":157}
        write(tmp_path/"settlements"/f"{epoch}.json",{**native,**extra})
    read(63)
    def private(epoch, hotkey=HOTKEY, price=50):
        return statement_payments([{**target,"epoch":epoch,"quote_microusd":price}],hotkey,tmp_path)[0]["payment"]
    result = private(63)
    assert result["status"] == "under_review" and result["observed_gross_alpha_rao"] == "10"
    assert result["distribution_epoch"] == 64 and result["event_index"] == 157 and "paid_alpha_rao" not in result
    assert private(63, other, 2)["observed_gross_alpha_rao"] == "0"
    assert private(63, price=49) == {"status":"unavailable"}
    assert private(64) == {"status":"unavailable"} and private(66) == {"status":"pending_receipt"}
    pub=public_page([dict(hotkey=HOTKEY,joined_at=None,last_funded_at=None,funded_runs=2,epochs={"63":50})],tmp_path)["miners"][0]
    assert (pub["payout_status"],pub["paid_alpha_rao"],pub["payout_reason"]) == ("unavailable",None,"settlement_under_review")
    read(64, ambiguous_recipient_uids=[{"uid":1}], miner_emissions_rao={"burn":70}, total_miner_rao=80,
         amounts={HOTKEY:{"quoted_microusd":50,"actual_rao":0},other:{"quoted_microusd":2,"actual_rao":0}})
    assert private(64)["status"] == "under_review" and "observed_gross_alpha_rao" not in private(64)
    read(65, supplier_targets_microusd={HOTKEY:5},amounts={HOTKEY:{"quoted_microusd":50,"actual_rao":None},
        other:{"quoted_microusd":2,"actual_rao":0}})
    assert private(65)["status"] == "under_review" and "observed_gross_alpha_rao" not in private(65)


def test_missing_receipt_uses_verified_cursor_when_watcher_read_fails(tmp_path):
    from lab_arena.collection_contributors import public_page, statement_payments

    status_file = tmp_path / "status.json"
    known = {"through": 26811}
    status = {
        "read_errors": {"settlement": "ValidatorChainSourceV2Error"},
        "last_read": {"settlement": known},
    }
    status_file.write_text(json.dumps(status))
    status_file.chmod(0o600)
    targets = [
        {"epoch": epoch, "quote_microusd": 7, "state_hash": "sha256:" + "a" * 64}
        for epoch in (26811, 26812)
    ]

    def payments():
        return [row["payment"] for row in statement_payments(targets, HOTKEY, tmp_path)]

    assert payments() == [{"status": "unavailable"}, {"status": "pending_receipt"}]
    row = {"hotkey": HOTKEY, "joined_at": None, "last_funded_at": None,
           "funded_runs": 1, "epochs": {"26812": 7}}
    assert public_page([row], tmp_path)["miners"][0]["payout_status"] == "pending"

    # A fresh cursor closes the old pending epoch. An absent immutable
    # receipt in a closed epoch still supplies no proof of payment.
    status["settlement"] = {"through": 26812}
    status_file.write_text(json.dumps(status))
    assert payments() == [{"status": "unavailable"}, {"status": "unavailable"}]
    status["settlement"] = None
    status_file.write_text(json.dumps(status))
    assert payments() == [{"status": "unavailable"}, {"status": "unavailable"}]
    status_file.write_text(json.dumps({"read_errors": status["read_errors"]}))
    assert payments() == [{"status": "unavailable"}, {"status": "unavailable"}]


def test_collection_status_runs_under_the_bounded_public_reader(monkeypatch):
    """The chain-backed status read must not occupy workers the light routes share."""
    import threading
    import time

    from lab_arena import api as api_module

    monkeypatch.setattr(api_module, "PUBLIC_OBJECT_READ_WORKER_LIMIT", 1)

    live = 0
    peak = 0
    guard = threading.Lock()

    def status():
        nonlocal live, peak
        with guard:
            live += 1
            peak = max(peak, live)
        time.sleep(0.05)
        with guard:
            live -= 1
        return {"status": "ok"}

    service = object.__new__(ArenaService)
    service.public_collection_status = status
    with TestClient(api_module.create_app(service)) as client:
        calls = [threading.Thread(target=lambda: client.get("/arena/v1/collection/status"))
                 for _ in range(4)]
        for call in calls:
            call.start()
        for call in calls:
            call.join()

    assert peak == 1


def test_one_page_reads_each_settled_epoch_once(tmp_path):
    """A page re-walks the same epochs for every miner; it must not re-resolve them per miner."""
    from lab_arena.collection_contributors import _payment_receipt, public_page

    def save(path, value):
        path.write_text(json.dumps(value))
        path.chmod(0o600)

    watch = tmp_path
    (watch / "settlements").mkdir()
    save(watch / "status.json", {"settlement": {"through": 8}})
    hotkeys = ["5" + chr(letter) * 47 for letter in (65, 66, 67)]
    quotes = {hotkey: 11000 for hotkey in hotkeys}
    amounts = {hotkey: {"quoted_microusd": 11000, "actual_rao": 7} for hotkey in hotkeys}
    for epoch in (7, 8):
        save(watch / "settlements" / f"{epoch}.json", {
            "schema": "leadpoet.collection.revealed_payment.v1",
            "result": "collection_recipients_observed", "quote_epoch": epoch,
            "distribution_epoch": epoch + 1, "quotes_microusd": quotes, "burn_hotkey": "burn",
            "amounts": amounts, "miner_emissions_rao": {hotkey: 7 for hotkey in hotkeys}})

    rows = [dict(hotkey=hotkey, joined_at="2026-11-26T00:00:00Z", last_funded_at=None,
                 funded_runs=2, epochs={"7": 11000, "8": 11000}) for hotkey in hotkeys]

    _payment_receipt.cache_clear()
    page = public_page(rows, watch)

    assert [miner["payout_status"] for miner in page["miners"]] == ["confirmed"] * 3
    assert [miner["paid_alpha_rao"] for miner in page["miners"]] == ["14"] * 3
    # Three miners over two shared epochs: two resolutions, not six.
    assert _payment_receipt.cache_info().misses == 2
    assert _payment_receipt.cache_info().hits == 0


# -- miners rows cache (INC-1307) ---------------------------------------------


def test_public_page_shares_missing_proof_only_until_the_next_request(tmp_path, monkeypatch):
    from hashlib import sha256
    from lab_arena import collection_contributors as contributors

    watch = tmp_path / ".local/share/leadpoet/collection/watch"
    (watch / "settlements").mkdir(parents=True)
    (watch / "settlement-resolutions").mkdir()
    keys = [HOTKEY, "5" + "B" * 47]
    rows = [dict(hotkey=key, joined_at=None, last_funded_at=None, funded_runs=1, epochs={"8": 10})
            for key in keys]
    receipt = {
        "schema": "leadpoet.collection.revealed_payment.v1", "result": "inspect",
        "quote_epoch": 8, "distribution_epoch": 9, "closed_at": "2026-11-27T03:23:00Z",
        "burn_hotkey": "burn", "total_miner_rao": 100, "ambiguous_recipient_uids": [],
        "other_mechanism_miner_rao": {}, "miner_emissions_rao": {keys[0]: 7, keys[1]: 0, "burn": 93},
        "quotes_microusd": dict.fromkeys(keys, 10),
        "amounts": {key: {"quoted_microusd": 10, "actual_rao": amount} for key, amount in zip(keys, (7, 0))},
    }
    raw = json.dumps(receipt).encode()
    digest = sha256(raw).hexdigest()
    last = {"quote_epoch": 8, "distribution_epoch": 9, "result": "inspect", "receipt_sha256": digest}

    def write(name, data):
        path = watch / name
        path.write_bytes(data)
        path.chmod(0o600)

    write("status.json", json.dumps({"settlement": {"through": 8, "last_paid": last}}).encode())
    reads = []
    read_file = contributors.read_file

    def count(path, **kwargs):
        reads.append(str(path.relative_to(watch)))
        return read_file(path, **kwargs)

    calls = []
    monkeypatch.setattr(contributors, "read_file", count)
    service = _miners_service(lambda name, args: calls.append(name) or rows, tmp_path, monkeypatch)
    with TestClient(create_app(service)) as client:
        def get_page():
            reads.clear()
            response = client.get("/arena/v1/collection/miners")
            assert response.status_code == 200
            return response.json()

        missing = get_page()
        assert [m["payout_status"] for m in missing["miners"]] == ["unavailable"] * 2
        assert missing["latest_payout"] == {"status": "unavailable"}
        assert reads == ["status.json", "settlements/8.json"]

        write("settlements/8.json", raw)
        inspecting = get_page()
        assert [m["payout_reason"] for m in inspecting["miners"]] == ["settlement_under_review"] * 2
        assert inspecting["latest_payout"] == {"status": "unavailable"}
        assert reads == ["status.json", "settlements/8.json", "settlement-resolutions/8.json"]

        write("settlement-resolutions/8.json", json.dumps({
            "schema": "leadpoet.collection.settlement_resolution.v1",
            "result": "signed_collection_weights_observed", "settlement_sha256": digest,
            "quote_epoch": 8, "distribution_epoch": 9, "applied_weight_states": {"7": {}},
        }).encode())
        confirmed = get_page()
        assert [m["paid_alpha_rao"] for m in confirmed["miners"]] == ["7", "0"]
        assert confirmed["latest_payout"]["shares"] == {keys[0]: 7, keys[1]: 0}
        assert reads == ["status.json", "settlement-resolutions/8.json"]

        # The chart still needs the watcher's current receipt digest on every read.
        last["receipt_sha256"] = "0" * 64
        write("status.json", json.dumps({"settlement": {"through": 8, "last_paid": last}}).encode())
        changed = get_page()
        assert changed["miners"] == confirmed["miners"]
        assert changed["latest_payout"] == {"status": "unavailable"}
        assert reads == ["status.json"]
        assert calls == ["collection_public_miners_v1"]


def _miner(hotkey):
    return dict(hotkey=hotkey, joined_at=None, last_funded_at=None, funded_runs=1, epochs={})


def _miners_service(rpc, tmp_path, monkeypatch):
    """A bare service wired just enough to exercise public_collection_miners."""
    import collections
    import threading
    from pathlib import Path
    from types import SimpleNamespace

    monkeypatch.setattr(Path, "home", staticmethod(lambda: tmp_path))
    service = object.__new__(ArenaService)
    service._config = SimpleNamespace(mode="live")
    service._chain_scope = lambda: ("finney", 71)
    service._pinned_round_id = lambda: None
    service._store = SimpleNamespace(_transport=SimpleNamespace(rpc=rpc))
    service._collection_miners_lock = threading.Lock()
    service._collection_miners_cache = collections.OrderedDict()
    service._collection_miners_flights = {}
    return service


def _age(service, after, seconds):
    read_at, rows = service._collection_miners_cache[after]
    service._collection_miners_cache[after] = (read_at - seconds, rows)


def _wait_until(predicate, timeout=5.0):
    import time

    deadline = time.monotonic() + timeout
    while not predicate():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.005)


def test_miners_rows_are_cached_and_the_page_is_rebuilt_each_read(tmp_path, monkeypatch):
    calls = []
    rows = [dict(_miner(str(i)), coldkey="private") for i in range(26)]
    service = _miners_service(lambda name, args: calls.append((name, args)) or rows,
                              tmp_path, monkeypatch)
    first = service.public_collection_miners()
    assert first["next"] == "24" and len(first["miners"]) == 25
    assert "private" not in json.dumps(first)
    first["miners"][0]["hotkey"] = "changed"
    assert service.public_collection_miners()["miners"][0]["hotkey"] == "0"
    assert calls == [("collection_public_miners_v1", {"p_after": None})]
    service.public_collection_miners(HOTKEY)
    assert calls[-1] == ("collection_public_miners_v1", {"p_after": HOTKEY})


def test_roster_only_reconciles_new_quotes_and_retries_missing_evidence(tmp_path, monkeypatch):
    from lab_arena import collection_contributors as contributors

    # The database does not promise epoch order. Advancing the cursor must pick
    # up a deferred quote even when it appeared before an already paid one.
    row = dict(_miner(HOTKEY), epochs={"9": 90, "7": 70, "8": 80})
    roster = contributors.MinerRoster([row])
    other = tmp_path / "other"
    for root in (tmp_path, other):
        (root / "settlements").mkdir(parents=True)

    def save(path, data):
        path.write_text(json.dumps(data))
        path.chmod(0o600)

    def publish(root, epoch, paid):
        quote = epoch * 10
        save(root / "settlements" / f"{epoch}.json", {
            "schema": "leadpoet.collection.revealed_payment.v1",
            "result": "collection_recipients_observed", "quote_epoch": epoch,
            "distribution_epoch": epoch + 1, "quotes_microusd": {HOTKEY: quote},
            "burn_hotkey": "burn", "amounts": {HOTKEY: {"quoted_microusd": quote, "actual_rao": paid}},
            "miner_emissions_rao": {HOTKEY: paid}, "total_miner_rao": paid,
            "closed_at": "2026-11-27T03:23:00Z",
        })

    seen = []
    receipt = contributors._payment_receipt

    def observe(path, epoch):
        seen.append(epoch)
        return receipt(path, epoch)

    monkeypatch.setattr(contributors, "_payment_receipt", observe)

    def read(through, expected, status, probes, *, root=tmp_path, source=roster):
        seen.clear()
        save(root / "status.json", {"settlement": {"through": through}})
        miner = source.page(root)["miners"][0]
        assert (miner["paid_alpha_rao"], miner["payout_status"]) == (expected, status)
        assert seen == probes
        return miner

    publish(tmp_path, 7, 7)
    read(7, "7", "pending", [7])["paid_alpha_rao"] = "changed"
    read(7, "7", "pending", [])
    read(8, None, "unavailable", [8])
    publish(tmp_path, 8, 8)
    read(8, "15", "pending", [8])
    publish(tmp_path, 9, 9)
    read(9, "24", "confirmed", [9])
    read(9, "24", "confirmed", [])
    read(True, None, "unavailable", [])
    read(7, "7", "pending", [7])
    publish(other, 7, 101)
    read(7, "101", "pending", [7], root=other)
    # A store refresh owns a separate quote set even at the same cursor.
    changed = contributors.MinerRoster([dict(row, epochs={"7": 71})])
    read(7, None, "unavailable", [7], root=other, source=changed)


def test_invalid_public_field_is_never_cached_or_forwarded(tmp_path, monkeypatch):
    bad = dict(_miner(HOTKEY), joined_at={"coldkey": "private"})
    # Three answers, not two: the boot prewarm consumes the first read, so the
    # reader below still has to be the one that meets the invalid roster.
    answers = iter([[bad], [bad], [_miner(HOTKEY)]])
    service = _miners_service(lambda name, args: next(answers), tmp_path, monkeypatch)
    with TestClient(create_app(service)) as client:
        _wait_until(lambda: not service._collection_miners_flights)
        response = client.get("/arena/v1/collection/miners")
        assert response.status_code == 503 and "private" not in response.text
        assert not service._collection_miners_cache
        assert client.get("/arena/v1/collection/miners").json()["miners"][0]["hotkey"] == HOTKEY


def test_malformed_roster_cannot_replace_a_good_reading(tmp_path, monkeypatch):
    from lab_arena.service import COLLECTION_MINERS_TTL

    answers = iter([[_miner(HOTKEY)], [dict(_miner(HOTKEY), epochs={"bad": 1})]])
    service = _miners_service(lambda name, args: next(answers), tmp_path, monkeypatch)
    service.public_collection_miners()
    _age(service, None, COLLECTION_MINERS_TTL + 1)
    cached = service._collection_miners_cache[None]
    assert service.public_collection_miners()["miners"][0]["hotkey"] == HOTKEY
    _wait_until(lambda: not service._collection_miners_flights)
    assert service._collection_miners_cache[None] is cached


def test_stale_rows_are_served_while_one_background_refresh_runs(tmp_path, monkeypatch):
    import threading

    from lab_arena.service import COLLECTION_MINERS_TTL

    release, started = threading.Event(), []
    answers = iter([[_miner("old")], [_miner("new")]])

    def rpc(name, args):
        started.append(args)
        if len(started) > 1:
            assert release.wait(5)
        return next(answers)

    service = _miners_service(rpc, tmp_path, monkeypatch)
    assert service.public_collection_miners()["miners"][0]["hotkey"] == "old"
    _age(service, None, COLLECTION_MINERS_TTL + 1)

    # The refresh is blocked in the store, yet every reader gets the stale rows at once.
    for _ in range(5):
        assert service.public_collection_miners()["miners"][0]["hotkey"] == "old"
    assert len(started) == 2, "exactly one refresh runs"
    release.set()
    _wait_until(lambda: not service._collection_miners_flights)
    assert service.public_collection_miners()["miners"][0]["hotkey"] == "new"
    assert len(started) == 2


def test_cold_reads_share_one_store_call(tmp_path, monkeypatch):
    import threading

    release, started = threading.Event(), []

    def rpc(name, args):
        started.append(args)
        assert release.wait(5)
        return [_miner(HOTKEY)]

    service = _miners_service(rpc, tmp_path, monkeypatch)
    results = []
    readers = [threading.Thread(target=lambda: results.append(service.public_collection_miners()))
               for _ in range(8)]
    for reader in readers:
        reader.start()
    _wait_until(lambda: started)
    release.set()
    for reader in readers:
        reader.join(5)
    assert len(started) == 1
    assert [page["miners"][0]["hotkey"] for page in results] == [HOTKEY] * 8


def test_cursor_cache_is_bounded_least_recently_used_first(tmp_path, monkeypatch):
    from lab_arena.service import COLLECTION_MINERS_CACHE_KEYS

    calls = []
    service = _miners_service(lambda name, args: calls.append(args["p_after"]) or [], tmp_path, monkeypatch)
    cursors = ["5" + format(i, "047d").replace("0", "A") for i in range(COLLECTION_MINERS_CACHE_KEYS + 6)]
    service.public_collection_miners(None)
    for cursor in cursors:
        service.public_collection_miners(cursor)
        service.public_collection_miners(None)  # Keep the first page recently used.
    cache = service._collection_miners_cache
    assert len(cache) == COLLECTION_MINERS_CACHE_KEYS
    assert None in cache and cursors[0] not in cache and cursors[-1] in cache
    assert calls.count(None) == 1


def test_store_error_serves_stale_rows_for_an_hour_then_fails(tmp_path, monkeypatch):
    """A store read that will not finish must not become a refused reader (INC-1307)."""
    import pytest

    from lab_arena import service as service_module
    from lab_arena import telemetry
    from lab_arena.service import (COLLECTION_MINERS_SERVE_CEILING,
                                   COLLECTION_MINERS_STALE_CEILING, COLLECTION_MINERS_TTL)
    from lab_arena.store import ArenaStoreUnavailable

    state = {"fail": False, "calls": 0}
    stale_notes = []

    def rpc(name, args):
        state["calls"] += 1
        if state["fail"]:
            raise ArenaStoreUnavailable("collection miners unavailable")
        return [_miner(HOTKEY)]

    def record(stage, outcome, **kwargs):
        if stage == "collection_miners_served_stale":
            stale_notes.append((outcome, kwargs.get("duration_ms", 0.0)))

    monkeypatch.setattr(service_module.telemetry, "record", record)
    assert telemetry is service_module.telemetry

    service = _miners_service(rpc, tmp_path, monkeypatch)
    page = service.public_collection_miners()
    state["fail"] = True
    _age(service, None, COLLECTION_MINERS_TTL + 1)
    # Failed refreshes keep the stale rows and the response shape unchanged.
    for _ in range(3):
        assert service.public_collection_miners() == page
        _wait_until(lambda: not service._collection_miners_flights)
    assert state["calls"] == 4
    assert stale_notes == []

    # Past the stale ceiling the page keeps answering, and says how old the reading is.
    _age(service, None, COLLECTION_MINERS_STALE_CEILING)
    assert service.public_collection_miners() == page
    _wait_until(lambda: not service._collection_miners_flights)
    assert len(stale_notes) == 1
    outcome, age_ms = stale_notes[0]
    assert outcome == "ok" and age_ms >= COLLECTION_MINERS_STALE_CEILING * 1000.0

    # An hour with nothing fresh is past the point of serving it.
    _age(service, None, COLLECTION_MINERS_SERVE_CEILING)
    with pytest.raises(ArenaStoreUnavailable):
        service.public_collection_miners()
    state["fail"] = False
    assert service.public_collection_miners() == page


def test_store_error_without_rows_reaches_every_waiting_reader(tmp_path, monkeypatch):
    import threading

    import pytest

    from lab_arena.store import ArenaStoreUnavailable

    release, started = threading.Event(), []

    def rpc(name, args):
        started.append(args)
        assert release.wait(5)
        raise ArenaStoreUnavailable("collection miners unavailable")

    service = _miners_service(rpc, tmp_path, monkeypatch)
    errors = []

    def read():
        try:
            service.public_collection_miners()
        except ArenaStoreUnavailable as exc:
            errors.append(exc)

    readers = [threading.Thread(target=read) for _ in range(4)]
    for reader in readers:
        reader.start()
    _wait_until(lambda: started)
    release.set()
    for reader in readers:
        reader.join(5)
    assert len(started) == 1 and len(errors) == 4
    assert service._collection_miners_cache == {} and service._collection_miners_flights == {}
    with pytest.raises(ArenaStoreUnavailable):
        service.public_collection_miners()
    assert len(started) == 2


def test_refresh_that_cannot_start_a_thread_keeps_serving_and_retries(tmp_path, monkeypatch):
    import threading

    import lab_arena.service as service_module

    real_thread = threading.Thread
    calls = []
    service = _miners_service(lambda name, args: calls.append(args) or [_miner(HOTKEY)],
                              tmp_path, monkeypatch)
    service.public_collection_miners()
    _age(service, None, service_module.COLLECTION_MINERS_TTL + 1)

    class _NoThread:
        def __init__(self, *args, **kwargs):
            pass

        def start(self):
            raise RuntimeError("can't start new thread")

    monkeypatch.setattr(service_module.threading, "Thread", _NoThread)
    assert service.public_collection_miners()["miners"][0]["hotkey"] == HOTKEY
    # The failed flight is released, so the next stale read leads a fresh refresh.
    assert service._collection_miners_flights == {}
    monkeypatch.setattr(service_module.threading, "Thread", real_thread)
    service.public_collection_miners()
    _wait_until(lambda: len(calls) == 2 and not service._collection_miners_flights)


def test_waiting_reader_gives_up_after_the_bounded_wait(tmp_path, monkeypatch):
    import pytest

    import lab_arena.service as service_module
    from lab_arena.service import ArenaStoreUnavailable

    service = _miners_service(lambda name, args: [], tmp_path, monkeypatch)
    stuck = service_module._MinersFlight()
    service._collection_miners_flights[None] = stuck
    monkeypatch.setattr(service_module, "COLLECTION_MINERS_WAIT", 0.05)
    with pytest.raises(ArenaStoreUnavailable):
        service.public_collection_miners()
    assert service._collection_miners_flights[None] is stuck

def test_pending_statement_exposes_only_observed_gross_until_validator_receipt(tmp_path):
    from lab_arena.collection_contributors import statement_payments
    directory = tmp_path / "distributions"
    directory.mkdir()
    state = "sha256:" + "a" * 64
    target = {"epoch": 26920, "state_hash": state, "quote_microusd": 22000000}
    (tmp_path/"status.json").write_text(json.dumps({"settlement": {"through": 26919}}))
    quote = {"epoch": 26920, "boundary": 9695916, "state_hash": state, "quotes_microusd": {HOTKEY: 22000000}}
    paid = {"epoch": 26921, "boundary": 9696276, "block_hash":"0x"+"a"*64,
            "closed_at":"2026-12-11T03:25:24+00:00","event_index":42,"total_miner_rao":110,
            "ambiguous_recipient_uids":[], "miner_emissions_rao": {HOTKEY:90,"burn":20}, "other_mechanism_miner_rao":{}}
    def write(e, doc):
        p = directory/f"{e}.json"
        p.write_text(json.dumps(doc))
        p.chmod(0o600)
    (tmp_path/"status.json").chmod(0o600)
    def result():
        return statement_payments([target], HOTKEY, tmp_path)[0]["payment"]
    assert result() == {"status":"pending_receipt"}
    write(26920, quote)
    write(26921, paid)
    seen = result()
    assert seen["status"] == "pending_receipt" and seen["observed_gross_alpha_rao"] == "90"
    assert seen["block"] == 9696276 and seen["event_index"] == 42 and "paid_alpha_rao" not in seen
    for change in ({"epoch":26920},{"total_miner_rao":1},{"ambiguous_recipient_uids":[1]},
                   {"other_mechanism_miner_rao":{"1":5}},{"miner_emissions_rao":{"burn":110}}):
        write(26921, dict(paid, **change))
        assert "observed_gross_alpha_rao" not in result()
    write(26921, paid)
    write(26920, dict(quote,quotes_microusd={HOTKEY:1}))
    assert "observed_gross_alpha_rao" not in result()

def test_prewarm_pays_the_cold_read_so_the_first_reader_does_not(tmp_path, monkeypatch):
    """A restart empties the cache; boot should run the store read, not a validator."""
    import threading
    calls = []
    release = threading.Event()
    def rpc(name, args):
        calls.append(args)
        release.wait(5.0)
        return []
    service = _miners_service(rpc, tmp_path, monkeypatch)
    service.prewarm_collection_miners()
    _wait_until(lambda: len(calls) == 1)
    # The warm is in flight and owns the cursor, so a reader arriving now joins it
    # instead of opening a second store read of its own.
    assert service._collection_miners_flights[None] is not None
    release.set()
    _wait_until(lambda: not service._collection_miners_flights)
    assert service._collection_miners_cache.get(None) is not None
    service.prewarm_collection_miners()
    assert calls == [{"p_after": None}]

def test_prewarm_never_fails_boot(tmp_path, monkeypatch):
    import lab_arena.service as service_module
    def rpc(name, args):
        raise RuntimeError("store down")
    service = _miners_service(rpc, tmp_path, monkeypatch)
    service.prewarm_collection_miners()
    _wait_until(lambda: not service._collection_miners_flights)
    assert service._collection_miners_cache.get(None) is None

    class _NoThread:
        def __init__(self, *a, **k):
            pass
        def start(self):
            raise RuntimeError("no thread")
    monkeypatch.setattr(service_module.threading, "Thread", _NoThread)
    service.prewarm_collection_miners()
    # The flight is released, so the next reader opens its own read rather than
    # waiting out COLLECTION_MINERS_WAIT on a read that never started.
    assert not service._collection_miners_flights
