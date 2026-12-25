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
                              "capacity": {"preview_slots": slots, "lanes": 128, "fundable": True}})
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
