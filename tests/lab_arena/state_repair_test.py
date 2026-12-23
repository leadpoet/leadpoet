"""Synthetic commitments only. No worker inputs, grades or authorization."""
from hashlib import sha256
import json

import pytest

from lab_arena import collection_base_skills as bs
from lab_arena import collection_experiment, collection_vault
from scripts.collection_evaluation_readiness import _rosters


def digest(i):
    return sha256(str(i).encode()).hexdigest()


def fixture():
    rows = []
    for wave in range(13):
        for code, model, cap in (
            ("G", bs.ranked.MUSE_GLIMMER, 23000), ("F", bs.ranked.MISTRAL_5_FLASH, 6000),
            ("N", bs.ranked.MISTRAL_5_NANO, 3000), ("D", bs.ranked.DEEPSEEK_V41_FLASH_1214, 23000),
            ("M", bs.ranked.MINI, 3000),
        ):
            prefix = f"SR{code}{wave:02d}"
            n = len(rows)
            rows.append(dict(ID=f"base-skills-repair-{prefix.lower()}-state", prefix=prefix,
                             block=digest(3000+n), model=model, arm="STATE", lane="state_repair",
                             cap=cap, tokens=16384, hashes=[digest(20*n+j) for j in range(20)],
                             schemas=[digest(1400+20*n+j) for j in range(20)]))
    return rows


def installed(path, monkeypatch, rows):
    data = bs.ranked.wire_bytes(rows)
    path.write_bytes(data)
    path.chmod(0o600)
    monkeypatch.setattr(bs, "STATE_PIN", sha256(data).hexdigest())
    return bs.state_rosters(path, ())


def test_hidden_file_complete_or_absent(tmp_path, monkeypatch):
    p = tmp_path / "test"
    assert bs.state_rosters(p, ()) == ()
    rows = fixture()
    new = installed(p, monkeypatch, rows)
    assert len(new) == 65
    assert not bs.state_rosters(p, (new[-1],))
    p.chmod(0o644)
    assert not bs.state_rosters(p, ())
    p.chmod(0o600)
    p.write_bytes(p.read_bytes() + b" ")
    assert not bs.state_rosters(p, ())
    monkeypatch.setattr(bs, "ROSTERS", tuple(r for r in bs.ROSTERS if r not in bs.STATE_ROSTERS) + new)
    assert set(_rosters([r.batch_id() for r in new])) == set(new)
    for i, roster in enumerate(new):
        assert roster.COUNT == 20 and roster.MAX_TOKENS == 16384
        spec = collection_experiment.load_experiment(roster.manifest(), "")
        assert spec.batch_id == roster.batch_id() and len(spec.slots) == 20
        assert roster.manifest()["arms"][0]["reasoning"] == "default"
        assert roster._matches_reasoning({}) and not roster._matches_reasoning({"reasoning": None})
        for j in (0, 1, 19):
            assert collection_vault._base_skill_request(new, roster.MODEL, digest(i*20+j)) == (
                roster, (roster.scenario_for(j), digest(1400+i*20+j)))


@pytest.mark.parametrize("change", [
    {"model": bs.ranked.MINI}, {"tokens": 32768}, {"arm": "A135"}, {"cap": 23001},
    {"lane": "sales_writing"}, {"prefix": "SRF00"}, {"block": digest(3001)},
    {"hashes": [digest(1)]*20}, {"schemas": []},
])
def test_wrong_assignment_does_not_open_partial_arm(tmp_path, monkeypatch, change):
    rows = fixture()
    rows[0].update(change)
    assert not installed(tmp_path / "bad", monkeypatch, rows)


def test_answer_shape_is_specific_to_the_signed_request(tmp_path, monkeypatch):
    rows = fixture()
    props = {"current": {}, "edits": {}, "sources": {}, "reason": {}, "action": {}}
    body = dict(response_format=dict(json_schema=dict(schema=dict(properties=props))))
    rows[0]["hashes"][0] = bs.ranked.digest(body)
    rows[0]["schemas"][0] = bs.ranked.digest(body["response_format"])
    roster = installed(tmp_path / "dummy", monkeypatch, rows)[0]

    def reply(obj):
        return dict(choices=[dict(finish_reason="stop", message=dict(role="assistant", content=json.dumps(obj)))])

    # Missing fields can repeat in ordered positions. Their semantic correctness belongs to the grader.
    state = dict(action="review", current=["?", "yes", "?", "North"], edits=[],
                 sources=["?", "E3", "?", "E2"], reason="unverified")
    assert roster.parse_state(reply(state), body, 0) == state
    for bad in (dict(action="review"), dict(state, current=[True]), dict(state, reason=0)):
        with pytest.raises(ValueError):
            roster.parse_state(reply(bad), body, 0)
    with pytest.raises(ValueError):
        roster.parse_state(reply(state), body, 1)


def test_linked_screen_needs_prior_pin_and_disjoint_inputs(tmp_path, monkeypatch):
    original = installed(tmp_path / "old", monkeypatch, fixture())
    monkeypatch.setattr(bs, "STATE_ROSTERS", original)
    p = tmp_path / "linked"
    rows = fixture()
    for i, item in enumerate(rows):
        item["prefix"] = "LR" + item["prefix"][2:]
        item["ID"] = "base-skills-repair-" + item["prefix"].lower() + "-state"
        item["block"] = digest(22000+i)
        item["hashes"] = [digest(10000+20*i+j) for j in range(20)]

    def pin():
        p.write_bytes(bs.ranked.wire_bytes(rows))
        p.chmod(0o600)
        monkeypatch.setattr(bs, "LINKED_PIN", sha256(p.read_bytes()).hexdigest())

    pin()
    assert not bs.linked_rosters(p, ())
    new = bs.linked_rosters(p, original)
    assert len(new) == 65 and new[0].prefix == "LRG00" and new[-1].prefix == "LRM12"
    assert new[0].SOURCE != original[0].SOURCE
    assert not bs.linked_rosters(p, original[:-1])
    assert not bs.state_rosters(p, ())
    assert not bs.linked_rosters(p, original + new)
    rows[0]["hashes"][0] = original[-1].hashes[-1]
    pin()
    assert not bs.linked_rosters(p, original)
