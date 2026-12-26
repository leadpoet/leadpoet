"""Offline private-panel evaluation, no keys or prompts in the checkout."""
from hashlib import sha256
import json
from types import SimpleNamespace

import pytest

from lab_arena import collection_scorecard as sc, collection_broker, collection_experiment, collection_prices
from scripts import collection_scorecard as planner


def fixture(n):
    return {"id": "fixture", "instruction": "Read the synthetic transcript.",
            "input": {"scorecard": {"rules": [f"Q{i+1}. criterion" for i in range(n)]}}}


@pytest.mark.parametrize("n", (3, 4))
def test_strict_schema_uses_only_visible_item_names(n):
    body = sc.request_for(fixture(n))
    assert sc.ranked.digest(body["response_format"]) in sc.RESPONSE_SCHEMA_HASHES
    assert body["provider"]["only"] == ["google-vertex/global"] and body["provider"]["zdr"]
    assert not body["provider"]["allow_fallbacks"] and body["reasoning"] == {"effort": "low"}
    schema = body["response_format"]["json_schema"]
    assert schema["strict"] is True
    assert schema["schema"]["properties"]["items"]["required"] == [f"Q{i+1}" for i in range(n)]
    assert len(sc.request_index()) == sc.COUNT
    assert sc.batch_id() == "pool-19bc4d2455ac432bc0ba0c2d267a68ce08c7410465cc1d47483b3db954d2e384"


def test_tampering_and_missing_inputs_block_claim(tmp_path):
    spec = sc.load(sc.manifest())
    with pytest.raises(ValueError, match="frozen"):
        sc.load(dict(sc.manifest(), mode="pilot"))
    inputs = sc.inputs_directory(tmp_path)
    inputs.mkdir(parents=True)
    (inputs / "requests.jsonl").write_bytes(b"{}\n")
    with pytest.raises(ValueError, match="digest"):
        sc.run(spec, tmp_path, None, None, None, None, None, None, None)


def test_disjoint_receipts():
    spec = sc.load(sc.manifest())
    windows = list(planner.windows())
    assert windows[0] == (0, 2)
    assert [i for lo, hi in windows for i in range(lo, hi)] == list(range(sc.COUNT))
    for lo, hi in windows:
        result = planner.plan(spec, lo)
        assert result["selected_slots"] == hi - lo
        assert result["selected_cap_microusd"] == (hi - lo) * sc.CAP_MICROUSD


@pytest.mark.parametrize("slot,valid", [(0, True), (1, False), (2, False)])
@pytest.mark.parametrize("filing,packet", [(False, False), (True, False), (False, True),
                                           (False, "email"), (False, "partner"), (False, "precedence"),
                                           (False, "audience"), (False, "muse")])
def test_paid_answers_replay_including_invalid_canary(monkeypatch, tmp_path, slot, valid, filing, packet):
    from lab_arena.service import LocalObjectStore
    from lab_arena.collection_journal import WorkflowJournal
    from lab_arena import collection_qualification

    roster = collection_qualification if filing else sc

    spec = sc.load(roster.manifest())
    job = dict(job_id="job-1", lease_token="lease", batch_id=spec.batch_id, mode="live", slot=slot,
               harness_commit=roster.SOURCE, model=sc.MODEL, scenario_id=roster.scenario_for(slot),
               budget_microusd=sc.CAP_MICROUSD, price_microusd=0, reward_rate_bps=13000,
               miner_hotkey="hk", owner_coldkey="ck")
    prompt = fixture(3)
    wire = sc.ranked.wire_bytes(roster.request_for(prompt))
    digest = sha256(wire).hexdigest()
    objects = LocalObjectStore(tmp_path)
    monkeypatch.setattr(roster, "installed", lambda _: [prompt] * 3)
    monkeypatch.setattr(roster, "slot_hashes", lambda: [digest] * 3)
    monkeypatch.setattr(collection_prices, "claim_at_current_price", lambda *a, **k: (job, {}))
    result = {"items": {f"Q{i+1}": {"met": False, "turns": []} for i in range(3)}}
    if filing:
        result = dict(decision="exclude", cited_sources=["R1"], missing_criteria=[], fit_score=None)
    content = json.dumps(result) if valid else "bad"
    reply = {"choices": [{"message": {"content": content}, "finish_reason": "stop"}]}
    raw = json.dumps(reply).encode()

    class Transport:
        def __init__(self, *a, **k):
            pass

        def scorecard_decision(self, body):
            assert sc.ranked.wire_bytes(body) == wire
            self.record_exchange("eval-0", digest, sha256(raw).hexdigest(), 200, 1234, "gen-1",
                                 wire, raw, vault_receipt={"signature": "fixture"})
            assert WorkflowJournal(objects, spec.batch_id, job["job_id"]).read_decision_exchange(
                "eval-0", digest)["response"].encode() == raw
            return reply

        def usage(self):
            return {"settled_microusd": 1234, "inflight_calls": 0, "reserved_or_uncertain_microusd": 0,
                    "providers": {"openrouter": {"used": 1, "inflight": 0}}}

    finished = []
    monkeypatch.setattr(collection_broker, "CollectionBroker", Transport)
    monkeypatch.setattr(collection_experiment, "finish_pool_job",
                        lambda intake, db, j, st, quality, artifact, epoch: finished.append((st, quality, artifact)))
    args = (spec, tmp_path, SimpleNamespace(claim_pool=print), None, objects,
            None, {}, lambda _: SimpleNamespace(coldkey="ck"), None)
    if packet:
        def parse_packet(result, body, assigned_slot):
            assert assigned_slot == slot and sc.ranked.wire_bytes(body) == wire
            return sc.parse(result)

        lane, hook = {True: ("facility_source_packet", "parse_packet"),
                      "email": ("email_revision", "parse_email"),
                      "partner": ("partner_binding", "parse_partner"),
                      "precedence": ("precedence_pair", "parse_precedence"),
                      "muse": ("muse_study", "parse_muse"),
                      "audience": ("audience_scope", "parse_audience")}[packet]
        monkeypatch.setattr(sc, "lane", lane, raising=False)
        monkeypatch.setattr(sc, hook, parse_packet, raising=False)
    if not valid and (slot < 2 or packet):
        with pytest.raises(ValueError):
            sc.run(*args)
        assert finished[0][0] == "failed"
    else:
        assert sc.run(*args) == 1
        assert finished[0][1]["training_status"] == "evaluation_only"
    [(status, _, link)] = finished
    row, = roster.attempts([dict(job, status=status, artifact_sha256=link)], objects, tmp_path)
    assert row["response"].encode() == raw and row["training_ok"] is False
    assert row["billing_complete"] == (status == "accepted")
    assert row["attempt"] == 1 and "not_forwarded" not in row
    if packet:
        assert row["miner_hotkey"] == "hk" and row["vault_receipt"] == {"signature": "fixture"}
        original = WorkflowJournal.read_decision_exchange
        for changed in ({"vault_receipt": None}, {"generation_id": "other"}, {"cost_microusd": 999}):
            monkeypatch.setattr(WorkflowJournal, "read_decision_exchange",
                                lambda *args: dict(original(*args), **changed))
            with pytest.raises(ValueError, match=f"{'packet' if packet is True else packet} evidence"):
                list(roster.attempts([dict(job, status=status, artifact_sha256=link)], objects, tmp_path))
    else:
        assert "vault_receipt" not in row and "miner_hotkey" not in row
    with pytest.raises(ValueError, match="lease"):
        list(roster.attempts([dict(job, scenario_id="SC-s99")], objects, tmp_path))


def test_export_retains_first_failure_with_journal_evidence(monkeypatch, tmp_path):
    from lab_arena.collection_journal import WorkflowJournal

    first = dict(job_id="original", batch_id=sc.batch_id(), mode="live", slot=6, attempt=1,
                 harness_commit=sc.SOURCE, model=sc.MODEL, scenario_id=sc.scenario_for(6),
                 budget_microusd=sc.CAP_MICROUSD, status="failed", unresolved=0, miner_cost_microusd=0)
    second = dict(first, job_id="another", attempt=2)
    monkeypatch.setattr(sc, "installed", lambda _: [fixture(3)] * 7)

    def proof(self, rid, digest):
        assert rid == "eval-0" and digest == sc.slot_hashes()[6] and self.run_id == "original"
        return dict(outcome="not_forwarded", observed_status=None, provider_generation_id=None)

    monkeypatch.setattr(WorkflowJournal, "read_interrupted_call", proof)
    a, b = sc.attempts([second, first], None, tmp_path)
    assert a["attempt"] == 1 and a["not_forwarded"] and a["microusd"] == 0
    assert b["attempt"] == 2 and "not_forwarded" not in b
