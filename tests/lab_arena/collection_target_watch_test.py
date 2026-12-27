"""Production regressions. Replay the signed daily sums and the held queue without network I/O."""
import copy
from datetime import datetime, timedelta, timezone
import json

import pytest

from scripts import collection_participation_watch as watch


def rows():
    out = []
    for i, amount in enumerate([3, 6_960_000, 5_070, 255_458, 36_640]):
        day = [22, 23, 23, 24, 25][i]
        out.append(dict(epoch=i, state_doc=dict(
            epoch=i, network="finney", netuid=71, issued_at=f"2026-12-{day}T0{i}:00:00Z",
            reward_basis=dict(schema_version="leadpoet.collection.fixed_run_quotes.v1",
                              quotes_microusd={"private": amount} if amount else {}))))
    return out[::-1]


def test_replay_daily_targets_and_sticky_alert(tmp_path):
    sample = rows()
    day = watch.closed_target_days(sample, lambda doc: None)
    assert day == {"utc_day": "2026-12-24", "target_microusd": 255458,
                   "previous_microusd": 6965070, "epochs": 1, "previous_epochs": 2}
    assert "private" not in json.dumps(day)
    watch.save(tmp_path, {"daily_targets": day})
    read = lambda: json.loads((tmp_path / "status.json").read_text())
    before = read()
    assert before["signals"][watch.TARGET_DROP] == "2026-12-24"
    watch.save(tmp_path, {"daily_targets": day})
    assert read()["event"] == before["event"]
    watch.save(tmp_path, {"read_errors": {"daily_targets": "ValueError"}})
    assert read()["signals"][watch.TARGET_DROP] and "daily_targets read unavailable" in read()["signals"]
    watch.save(tmp_path, {"daily_targets": dict(day, previous_microusd=0)})
    assert watch.TARGET_DROP not in read()["signals"]
    sample[1]["state_doc"]["reward_basis"]["quotes_microusd"] = {}
    assert watch.closed_target_days(sample, lambda doc: None)["target_microusd"] == 0


def test_gap_duplicate_truncation_chain_and_signature_are_not_zero_demand():
    sample = rows()
    bad = copy.deepcopy(sample)
    bad[1]["state_doc"]["netuid"] = 9
    for seq in (sample[:-1], sample[:1] + sample[2:], sample + [sample[-1]], bad, []):
        with pytest.raises(ValueError):
            watch.closed_target_days(seq, lambda doc: None)
    def reject(doc):
        raise ValueError("bad signature")
    with pytest.raises(ValueError, match="bad signature"):
        watch.closed_target_days(sample, reject)


def test_sustained_preview_without_starts_is_not_an_empty_roster():
    now = datetime(2026, 12, 25, tzinfo=timezone.utc)
    obs = dict(reserve=dict(starts_30m=0, unissued=568, draws=0),
               capacity=dict(preview_slots=0, fundable=True, lanes=128))
    assert not watch.preview_idle(obs, {}, now)
    obs["capacity"]["preview_slots"] = 8
    first = watch.preview_idle(obs, {}, now)
    assert not first["alert"]
    later = now + timedelta(minutes=16)
    assert watch.preview_idle(obs, first, later)["alert"]
    for change in ({"reserve": {"starts_30m": 1}}, {"capacity": {"preview_slots": 0}},
                   {"capacity": {"fundable": False}}, {"capacity": {}}):
        assert not watch.preview_idle(dict(obs, **change), first, later)


def test_desktop_recovers_daily_drop_even_if_latest_event_has_advanced(tmp_path):
    from scripts.collection_watch_desktop import deliver
    shown = []
    def sample(n, signals):
        return {"event": {"number": n, "changes": {"validator commitments pending reveal": 1}},
                "signals": signals}
    deliver(tmp_path, lambda: sample(9, {}), shown.append)
    active = {watch.TARGET_DROP: "2026-12-24", watch.PREVIEW_IDLE: True}
    deliver(tmp_path, lambda: sample(12, active), shown.append)
    assert watch.TARGET_DROP in shown[-1] and watch.PREVIEW_IDLE in shown[-1]
    deliver(tmp_path, lambda: sample(14, active), shown.append)
    assert watch.TARGET_DROP not in shown[-1]


def test_small_live_window_warns_about_capacity_without_claiming_idleness(tmp_path):
    def observe(slots):
        watch.save(tmp_path, {"reserve": {"windows": 0, "draws": 0, "starts_30m": 4, "unissued": 568 + slots},
                              "capacity": queue_sample(slots)["capacity"]})
        return json.loads((tmp_path / "status.json").read_text())
    active = observe(4)
    assert active["runway"]["stage"] == "exhausted" and active["runway"]["supply"] == 4
    assert not any("miners are idle" in key for key in active["signals"])
    assert len([k for k in active["signals"] if "below one worker wave" in k]) == 1
    assert observe(3)["event"] == active["event"]
    empty = observe(0)
    assert empty["runway"]["stage"] == "exhausted" and empty["runway"]["supply"] == 0
    assert empty["event"]["number"] == active["event"]["number"] + 1
    assert watch.EMPTY_PREVIEW in empty["signals"]
    assert observe(0)["event"] == empty["event"]


def queue_sample(slots, starts=1):
    # Unissued includes holds and retired work. Only the filtered preview can start.
    return {"reserve": {"windows": 1, "draws": 0, "starts_30m": starts, "unissued": 568},
            "dispatch": {"preview_batches": 1},
            "capacity": {"preview_slots": slots, "lanes": 128, "fundable": True,
                         "inventory": [], "held_failures": [], "hour": []}}


@pytest.mark.parametrize("source", ["dispatch", "capacity", "reserve"])
def test_partial_observation_cannot_close_a_queue_shortage(tmp_path, source):
    def observe(sample):
        watch.save(tmp_path, sample)
        return json.loads((tmp_path / "status.json").read_text())

    empty = observe(queue_sample(0))
    outage = queue_sample(128)
    outage.pop("reserve" if source == "reserve" else "capacity")
    if source == "dispatch":
        outage.pop("dispatch")
    outage["read_errors"] = {source: "TimeoutError"}
    stale = observe(copy.deepcopy(outage))
    assert stale["runway"] == dict(empty["runway"], stale=True)
    assert stale["signals"][watch.EMPTY_PREVIEW] and stale["signals"][watch.RESERVE_ALERT]
    assert stale["signals"][source + " read unavailable"]
    assert observe(outage)["event"] == stale["event"]
    restored = observe(queue_sample(128))
    assert restored["runway"]["stage"] == "ok" and not restored["runway"].get("stale")
    assert not {watch.EMPTY_PREVIEW, watch.RESERVE_ALERT, source + " read unavailable"} & restored["signals"].keys()


def test_capacity_outage_never_invents_supply_or_restarts_an_active_stall(tmp_path):
    fault = {"read_errors": {"capacity": "TimeoutError"}, "reserve": queue_sample(0, 0)["reserve"]}
    read = lambda: json.loads((tmp_path / "status.json").read_text())
    watch.save(tmp_path, fault.copy())
    assert read()["runway"]["stage"] == "unknown"
    since = (datetime.now(timezone.utc) - timedelta(minutes=20)).isoformat()
    (tmp_path / "status.json").write_text(json.dumps({"preview_idle": {"since": since, "alert": True}}))
    watch.save(tmp_path, queue_sample(8, 0))
    assert read()["signals"][watch.PREVIEW_IDLE]
    watch.save(tmp_path, fault.copy())
    assert read()["signals"][watch.PREVIEW_IDLE] and read()["preview_idle"]["since"] == since
    watch.save(tmp_path, queue_sample(8, 1))
    assert watch.PREVIEW_IDLE not in read()["signals"]


def test_failed_capacity_publication_cannot_announce_recovery(tmp_path, monkeypatch):
    watch.save(tmp_path, queue_sample(0))
    write = watch._write_snapshot

    def fail_detail(path, data):
        if path.name == "capacity.json":
            raise OSError("private details")
        write(path, data)

    monkeypatch.setattr(watch, "_write_snapshot", fail_detail)
    watch.save(tmp_path, queue_sample(128))
    status = json.loads((tmp_path / "status.json").read_text())
    assert "capacity" not in status and status["read_errors"]["capacity"] == "OSError"
    assert status["runway"]["stale"] and status["signals"][watch.EMPTY_PREVIEW]
    assert status["event"]["changes"] == {"capacity read unavailable": 1}
    assert "private details" not in str(status)


def test_failed_status_write_cannot_log_an_unpublished_recovery(tmp_path, monkeypatch, capsys):
    watch.save(tmp_path, queue_sample(0))
    capsys.readouterr()
    write = watch._write_snapshot

    def fail_status(path, data):
        if path.name == "status.json":
            raise OSError("disk full")
        write(path, data)

    monkeypatch.setattr(watch, "_write_snapshot", fail_status)
    with pytest.raises(OSError, match="disk full"):
        watch.save(tmp_path, queue_sample(128))
    assert not capsys.readouterr().out
    status = json.loads((tmp_path / "status.json").read_text())
    assert status["signals"][watch.EMPTY_PREVIEW]


def test_an_upper_bound_can_prove_a_shortage_but_never_a_recovery(tmp_path):
    watch.save(tmp_path, queue_sample(128))
    no_window = dict(queue_sample(0)["reserve"], windows=0)
    watch.save(tmp_path, {"reserve": no_window, "read_errors": {"capacity": "TimeoutError"}})
    read = lambda: json.loads((tmp_path / "status.json").read_text())
    assert read()["signals"][watch.RESERVE_ALERT] and read()["runway"]["stale"]
    watch.save(tmp_path, {"read_errors": {"reserve": "StoreUnavailable"}})
    assert read()["signals"]["capacity read unavailable"] and read()["signals"][watch.RESERVE_ALERT]
    watch.save(tmp_path, queue_sample(128))
    assert "capacity read unavailable" not in read()["signals"]


def test_gap_does_not_count_towards_a_new_stall_or_hide_an_observed_start():
    now = datetime(2026, 12, 25, tzinfo=timezone.utc)
    since = now - timedelta(minutes=30)
    fault = {"read_errors": {"capacity": "TimeoutError"}, "reserve": queue_sample(0, 0)["reserve"]}
    pending = {"since": since.isoformat(), "alert": False}
    assert not watch.preview_idle(fault, pending, now)
    assert not watch.preview_idle(dict(fault, reserve=queue_sample(0, 1)["reserve"]), dict(pending, alert=True), now)


@pytest.mark.parametrize("slots", [None, -1, True, "0"])
def test_invalid_preview_never_falls_back_to_gross_supply(tmp_path, slots):
    sample = queue_sample(slots)
    if slots is None:
        del sample["capacity"]["preview_slots"]
    watch.save(tmp_path, sample)
    status = json.loads((tmp_path / "status.json").read_text())
    assert status["runway"]["stage"] == "unknown"
    assert status["signals"]["capacity read unavailable"] and "capacity" not in status
