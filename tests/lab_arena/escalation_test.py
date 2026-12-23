"""The quick and default paths are separate, exactly bound evaluation requests."""
from hashlib import sha256
import json

import pytest

from lab_arena import collection_base_skills as bs, collection_vault as vault


def digest(i):
    return sha256(str(i).encode()).hexdigest()


def test_quick_reasoning_contract():
    s = bs.Roster("mock", "EQG00", digest(0), digest(1), (digest(2),), arm="EQ", lane="escalation", COUNT=1)
    assert s.manifest()["arms"][0]["reasoning"] == "off"
    assert s._matches_reasoning({"reasoning": {"enabled": False}})
    assert not s._matches_reasoning({})
    assert not s._matches_reasoning({"reasoning": {"enabled": False}, "reasoning_effort": "low"})
    reply = {"choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": json.dumps(
        dict(first="ASK", second="WAIT", third="APPROVE", fourth="DECLINE"))}}]}
    assert s.parse(reply)["first"] == "ASK"
    reply["choices"][0]["message"]["content"] = '{"action":"APPROVE"}'
    with pytest.raises(ValueError):
        s.parse(reply)


def test_only_complete_disjoint_pairs_admitted(tmp_path, monkeypatch):
    rows = []
    for wave in range(13):
        for key, model, cap in bs._STATE_TERMS:
            for arm in ("EQ", "ED"):
                prefix = f"{arm}{key}{wave:02d}"
                i = len(rows)
                rows.append(dict(ID="base-skills-escalation-" + prefix.lower(), prefix=prefix, block=digest(3000+i),
                                 model=model, cap=cap, arm=arm, tokens=16384, lane="escalation",
                                 hashes=[digest(20*i+j) for j in range(20)], schemas=[digest(7777)]*20))
    file = tmp_path / "private"
    old = tuple(bs.Roster("legacy" + str(n), f"O{n}", digest(9000+n), digest(8888), (digest(6000+n),))
                for n in range(130))
    monkeypatch.setattr(bs, "STATE_ROSTERS", old[:65])
    monkeypatch.setattr(bs, "LINKED_ROSTERS", old[65:])

    def install(r):
        data = bs.ranked.wire_bytes(r)
        file.write_bytes(data)
        file.chmod(0o600)
        monkeypatch.setattr(bs, "ESCALATION_PIN", sha256(data).hexdigest())
        return bs.escalation_rosters(file, old)

    new = install(rows)
    assert len(new) == 130
    assert new[0].prefix == "EQG00" and new[-1].prefix == "EDM12"
    assert new[1].manifest()["arms"][0]["reasoning"] == "default"
    assert new[1]._matches_reasoning({}) and not new[1]._matches_reasoning({"reasoning": {"enabled": False}})
    assert vault._base_skill_request(new, new[0].MODEL, rows[0]["hashes"][0])[0] is new[0]
    assert not bs.escalation_rosters(file, old[:-1])
    file.chmod(0o644)
    assert not bs.escalation_rosters(file, old)
    assert not install(rows[:-1])
    assert not install(rows[::-1])
    for change in [dict(cap=999999), dict(model="other"), dict(arm="EQ"), dict(tokens=32),
                   dict(hashes=rows[0]["hashes"]), dict(hashes=[old[-1].hashes[0]] + rows[1]["hashes"][1:])]:
        assert not install([rows[0], dict(rows[1], **change), *rows[2:]])
