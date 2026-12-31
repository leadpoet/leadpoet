"""Decode the superseded Finney runtime 606 (blocks 9834082-9834221) with its measured profile.

No SN71 reveal exists in the 606 window, so block 9834156 (the epoch 27304
distribution boundary) is checked by full decoding instead of a reveal proof.
"""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from scalecodec.base import RuntimeConfigurationObject, ScaleBytes
from scalecodec.type_registry import load_type_registry_preset

import leadpoet_canonical.subtensor_events_v2 as events_v2
from lab_arena.chain_source import ValidatorChainSourceV2
from leadpoet_canonical.chain_source_v2 import system_event_count_storage_key, system_events_storage_key
from leadpoet_canonical.subtensor_events_v2 import (
    SubtensorEventsV2Error, decode_system_events_v2, load_subtensor_events_profile_v2,
    validate_subtensor_events_profile_v2,
)
from scripts.measure_subtensor_events_profile import profile_from_fixture

FIXTURE = json.loads((Path(__file__).parent / "fixtures" /
                      "subtensor_events_spec606_block9834156.json").read_bytes())
EVENTS = bytes.fromhex(FIXTURE["system_events"][2:])
COUNT = bytes.fromhex(FIXTURE["system_event_count"][2:])


def _observed():
    return dict(genesis_hash=FIXTURE["genesis_hash"], spec_version=606,
                transaction_version=FIXTURE["runtime_version"]["transactionVersion"],
                metadata_raw=bytes.fromhex(FIXTURE["metadata_hex"][2:]),
                runtime_code_hash=FIXTURE["runtime_code_storage_hash"])


def _independent_records():
    config = RuntimeConfigurationObject()
    config.update_type_registry(load_type_registry_preset("core"))
    metadata = config.create_scale_object("MetadataVersioned", data=ScaleBytes(FIXTURE["metadata_hex"]))
    metadata.decode()
    config.add_portable_registry(metadata)
    profile = load_subtensor_events_profile_v2(spec_version=606)
    decoder = config.create_scale_object(
        "scale_info::" + str(profile["storage"]["events"]["type_id"]),
        data=ScaleBytes(FIXTURE["system_events"]), metadata=metadata)
    records = decoder.decode()
    assert decoder.data.offset == len(EVENTS)
    return records


def test_spec606_profile_is_measured_and_bound_to_the_finalized_runtime():
    registered = load_subtensor_events_profile_v2(spec_version=606)
    assert registered == profile_from_fixture(FIXTURE)
    assert FIXTURE["runtime_version"]["specVersion"] == 606
    validate_subtensor_events_profile_v2(registered, **_observed())
    for neighbour in (604, 607):
        with pytest.raises(SubtensorEventsV2Error, match="spec version"):
            validate_subtensor_events_profile_v2(
                load_subtensor_events_profile_v2(spec_version=neighbour), **_observed())
        with pytest.raises(SubtensorEventsV2Error, match="metadata differs"):
            validate_subtensor_events_profile_v2(
                load_subtensor_events_profile_v2(spec_version=neighbour),
                **{**_observed(), "spec_version": neighbour})
    assert {604, 606, 607} <= set(events_v2.DEFAULT_PROFILE_PATHS)


def test_spec606_boundary_block_decodes_every_record():
    profile = load_subtensor_events_profile_v2(spec_version=606)
    records = decode_system_events_v2(EVENTS, profile=profile, event_count_raw=COUNT)
    independent = _independent_records()
    assert len(records) == len(independent) == int.from_bytes(COUNT, "little") == 334
    assert [(r["runtime_event"], r["pallet_event"], r["phase"]) for r in records] == [
        (r["module_id"], r["event_id"], r["phase"]) for r in independent]


def test_spec606_fails_closed_without_its_profile(monkeypatch):
    monkeypatch.setattr(events_v2, "DEFAULT_PROFILE_PATHS",
                        {k: v for k, v in events_v2.DEFAULT_PROFILE_PATHS.items() if k != 606})
    with pytest.raises(SubtensorEventsV2Error, match="unavailable"):
        load_subtensor_events_profile_v2(spec_version=606)


def test_spec606_boundary_miner_payment_event_is_read():
    """The Muse payment check reads SN71 IncentiveAlphaEmittedToMiners at this boundary."""
    independent = _independent_records()
    hits = [i for i, r in enumerate(independent) if r["event_id"] == "IncentiveAlphaEmittedToMiners"]
    assert hits == [183] and independent[183]["attributes"]["netuid"] == 71
    values = list(independent[183]["attributes"]["emissions"])
    hotkeys = ["miner-%d" % uid for uid in range(len(values))]
    paid = {hotkeys[uid]: amount for uid, amount in enumerate(values) if amount}
    assert paid and independent[183]["phase"] == "Initialization"
    storage = {system_events_storage_key(): FIXTURE["system_events"],
               system_event_count_storage_key(): FIXTURE["system_event_count"]}

    def archive_call(*, method, params, request_id):
        assert method == "state_getRuntimeVersion" and params == [FIXTURE["metadata_block_hash"]]
        return FIXTURE["runtime_version"]

    def muse_storage(key, digest):
        assert digest == FIXTURE["block_hash"]
        return storage[key]

    source = SimpleNamespace(_archive_call=archive_call, _muse_storage=muse_storage)
    receipt = {"parent_hash": FIXTURE["metadata_block_hash"], "block_hash": FIXTURE["block_hash"],
               "event_index": 183, "miner_emissions_rao": paid}
    ValidatorChainSourceV2._check_muse_event(source, receipt, hotkeys, hotkeys)
    with pytest.raises(Exception, match="differs"):
        ValidatorChainSourceV2._check_muse_event(
            source, {**receipt, "miner_emissions_rao": {**paid, hotkeys[0]: paid.get(hotkeys[0], 0) + 1}},
            hotkeys, hotkeys)
