from types import SimpleNamespace

import pytest

from lab_arena import chain, collection_governor as gov, collection_weight_gate as gate
from lab_arena.collection_shard_chain import _validate

HOTKEY = gate.DEFAULT_HOTKEY


class Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


def make_gate(reads, clock=None, max_age=1080):
    logs = []

    def read():
        value = reads.pop(0)
        if isinstance(value, Exception):
            raise value
        return {"head": 10_000, "last_update": 10_000 - value, "age": value}

    return gate.WeightGate(read, max_age, clock=clock or Clock(), log=logs.append), logs


def test_stays_open_when_weights_are_fresh():
    g, logs = make_gate([360])
    assert g.paused() is False
    assert logs[-1]["state"] == "open" and logs[-1]["blocks_since_weights"] == 360


def test_pauses_past_threshold_and_resumes_after_fresh_set():
    clock = Clock()
    g, logs = make_gate([1081, 5], clock)
    assert g.paused() is True
    assert logs[-1] == {"event": "collection_weight_gate", "state": "paused", "paused": True,
                        "blocks_since_weights": 1081, "head": 10_000, "last_update": 8_919,
                        "max_age_blocks": 1080}
    clock.now = 30
    assert g.paused() is True  # cached; no second chain read inside the window
    clock.now = 61
    assert g.paused() is False
    assert logs[-1]["state"] == "open"


def test_threshold_is_exclusive():
    g, _ = make_gate([1080])
    assert g.paused() is False


def test_stays_open_when_read_fails():
    clock = Clock()
    g, logs = make_gate([chain.ArenaChainError("rpc blip"), 2000], clock)
    assert g.paused() is False
    assert logs[-1] == {"event": "collection_weight_gate", "state": "read_failed", "paused": False,
                        "error": "ArenaChainError"}
    clock.now = 61
    assert g.paused() is True


def test_zero_threshold_disables():
    g, _ = make_gate([], max_age=0)
    assert g.paused() is False


def test_settings_from_environment():
    assert gate.settings({}) == (1080, 0, HOTKEY)
    assert gate.settings({gate.MAX_AGE_ENV: "720", gate.UID_ENV: "3", gate.HOTKEY_ENV: "x"}) == (720, 3, "x")
    assert gate.settings({gate.MAX_AGE_ENV: "nope"}) == (1080, 0, HOTKEY)


def test_governed_claim_is_held_while_paused_and_admitted_when_open():
    sent = []
    db = SimpleNamespace(rpc=lambda op, args: sent.append(op) or {"job_id": "j"})
    paused = SimpleNamespace(paused=lambda: True)
    intake = gov.GovernedIntake(db, None, 200, {}, lambda: 200, weight_gate=paused)
    params = dict(batch="pool-x", models=[], terms_hash="t")
    assert intake._lease("tok", "*", **params) is None
    assert sent == []
    intake.weight_gate = SimpleNamespace(paused=lambda: False)
    assert intake._lease("tok", "*", **params) == {"job_id": "j", "lease_token": "tok"}
    assert sent == ["collection_governed_claim_v1"]


def test_shard_reader_accepts_weight_age_only_without_argument():
    _validate("weight_age", None)
    with pytest.raises(ValueError):
        _validate("weight_age", True)


class _Substrate:
    def __init__(self, keys, updates, head=5000):
        self.keys, self.updates, self.head = keys, updates, head

    def get_chain_finalised_head(self):
        return "0x" + "ab" * 32

    def get_block_number(self, block_hash=None):
        return self.head

    def query(self, module, storage_function, params=None, block_hash=None):
        assert module == "SubtensorModule" and block_hash == "0x" + "ab" * 32
        if storage_function == "Keys":
            return self.keys.get(params[1])
        assert storage_function == "LastUpdate" and params == [71]
        return self.updates


def _chain(substrate):
    config = chain.ArenaChainConfig("wss://example.invalid", 71, "finney", 15)
    return chain.ArenaChain(config, substrate, metagraph_source=lambda *a: None)


def test_validator_weight_age_reads_last_update_at_finalized_head():
    graph = _chain(_Substrate({0: HOTKEY}, [3800, 1]))
    assert graph.validator_weight_age(0, HOTKEY) == {"head": 5000, "last_update": 3800, "age": 1200}


def test_validator_weight_age_refuses_a_reassigned_uid():
    graph = _chain(_Substrate({0: "5GrwvaEF5zXb26Fz9rcQpDWS57CtERHpNehXCPcNoHGKutQY"}, [3800]))
    with pytest.raises(chain.ArenaChainError):
        graph.validator_weight_age(0, HOTKEY)
