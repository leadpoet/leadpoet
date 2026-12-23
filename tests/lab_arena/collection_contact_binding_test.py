"""Only the independently pinned pilot can bind a clear request to an existing roster."""

from hashlib import sha256
import importlib.util
import json

import pytest

from scripts import collection_contact_pilot as p
from tests.lab_arena.collection_contact_pilot_test import record


def _spec():
    spec = importlib.util.spec_from_file_location("test_contact_release", p.spec.__file__)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_receipts_bind_only_the_exact_released_pilot(tmp_path, monkeypatch):
    bank = p.bank
    raw = json.dumps(record()).encode()
    pin = sha256(raw).hexdigest()
    registry, selected = p.candidate(raw, pin)
    file = tmp_path / "cases.json"
    file.write_text(json.dumps(registry))
    tested = sha256(file.read_bytes()).hexdigest()
    expected = p._rosters(tested, selected)
    # A syntactically valid bank alone cannot enable the pilot.
    monkeypatch.setattr(bank, "CASES_CLEAR", file)
    monkeypatch.setattr(bank, "CASES_CLEAR_SHA256", tested)
    bank.manifest.cache_clear()
    bank._by_unit.cache_clear()
    try:
        assert set(_spec().ALL_STAGES).isdisjoint(p.ARMS)
        monkeypatch.setattr(bank, "CONTACT_V1_REGISTRY_SHA256", tested, raising=False)
        live = _spec()
        assert set(live.ALL_STAGES) - set(p.spec.ALL_STAGES) == set(p.ARMS)
        total = 0
        for stage, (model, provider) in p.ARMS.items():
            roster = live.stage_roster(stage)
            assert roster == expected[stage]
            assert live.stage_protocol(stage) == "clear"
            assert not live.stage_reasoning_off(stage)
            assert live.stage_routes(stage) == {model: provider}
            assert live.stage_units(stage) == record()["pilot_units"]
            assert live.load(live.plan(stage)[0]).batch_id == roster.batch_id
            for unit in roster.units:
                assert live.protocol_stage("clear", model, unit, provider) == stage
                assert live.protocol_stage("clear", model, unit, "wrong") is None
            assert live.protocol_stage("clear", model, registry["cases"][5]["unit"], provider) is None
            for scope in ("canary", "remainder"):
                _, summary = p.panel._preview(roster, live.stage_arms(stage)[0], stage,
                                              live.canary_size(stage), scope, None)
                _, candidate = p.panel._preview(expected[stage], p.CARD, stage, 2, scope, None)
                assert summary == candidate
                total += summary["maximum_inference_microusd"]
            changed = live.plan(stage)[0]
            changed["arms"][0]["budget_microusd"] += 1
            with pytest.raises(ValueError):
                live.load(changed)
        assert total == 19_000_000
        file.write_bytes(file.read_bytes() + b" ")
        bank.manifest.cache_clear()
        bank._by_unit.cache_clear()
        with pytest.raises(bank.PPanelError):
            _spec().stage_roster("ci1_kimi")
    finally:
        bank.manifest.cache_clear()
        bank._by_unit.cache_clear()
