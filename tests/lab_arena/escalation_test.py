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


def test_conflict_never_disables_mandatory_reasoning(tmp_path, monkeypatch):
    previous = tuple(bs.Roster("old" + str(i), f"P{i}", digest(5000+i), digest(8123), (digest(7000+i),))
                     for i in range(130))
    monkeypatch.setattr(bs, "ESCALATION_ROSTERS", previous)
    file = tmp_path / "conflict"

    def install(rows):
        raw = bs.ranked.wire_bytes(rows)
        file.write_bytes(raw)
        file.chmod(0o600)
        monkeypatch.setattr(bs, "CONFLICT_PIN", sha256(raw).hexdigest())
        return bs.conflict_rosters(file, previous)

    rows = []
    for wave in range(13):
        for arm, terms in [("ED", bs._STATE_TERMS), ("EQ", bs._STATE_TERMS[-2:])]:
            for key, model, cap in terms:
                prefix = f"C{arm[1]}{key}{wave:02d}"
                i = len(rows)
                rows.append(dict(ID="base-skills-conflict-" + prefix.lower(), prefix=prefix, block=digest(3000+i),
                                 model=model, cap=cap, arm=arm, tokens=16384, lane="escalation",
                                 hashes=[digest(20*i+j) for j in range(20)], schemas=[digest(7777)]*20))
    accepted = install(rows)
    assert len(accepted) == 91
    assert [s.prefix for s in accepted[:7]] == ["CDG00", "CDF00", "CDN00", "CDD00", "CDM00", "CQD00", "CQM00"]
    for s in accepted:
        quick = s.prefix.startswith("CQ")
        assert not quick or s.MODEL in (bs.ranked.MINI, bs.ranked.DEEPSEEK_V41_FLASH_1214)
        assert s._matches_reasoning({}) is not quick
        assert s._matches_reasoning({"reasoning": {"enabled": False}}) is quick
        assert s.manifest()["arms"][0]["reasoning"] == ("off" if quick else "default")
        assert vault._base_skill_request(accepted, s.MODEL, s.hashes[0])[0] is s
    assert not bs.conflict_rosters(file, previous[:-1])
    file.chmod(0o644)
    assert not bs.conflict_rosters(file, previous)
    assert not install(rows[1:])
    for i in range(3):
        row = dict(rows[i], arm="EQ", prefix="CQ" + rows[i]["prefix"][2:])
        row["ID"] = "base-skills-conflict-" + row["prefix"].lower()
        assert not install(rows[:i] + [row] + rows[i+1:])
    assert not install([dict(rows[0], hashes=[previous[0].hashes[0]] + rows[0]["hashes"][1:]), *rows[1:]])
    assert not install([*rows[:5], dict(rows[5], model=rows[0]["model"]), *rows[6:]])
    assert not install([*rows[:5], dict(rows[5], cap=100), *rows[6:]])
    assert not install([*rows[:5], dict(rows[5], hashes=rows[1]["hashes"]), *rows[6:]])


def test_authority_pairs_only_allow_reviewed_full_reasoning(tmp_path, monkeypatch):
    conflict = tuple(bs.Roster("prior" + str(i), f"CD{i}", digest(9000+i), digest(8100), (digest(5000+i),))
                     for i in range(91))
    monkeypatch.setattr(bs, "CONFLICT_ROSTERS", conflict)
    file = tmp_path / "authority"
    rows = []
    for wave in range(13):
        for key, model, cap in bs._STATE_TERMS:
            if key not in "GND":
                continue
            prefix = f"ZD{key}{wave:02d}"
            i = len(rows)
            rows.append(dict(ID="base-skills-authority-" + prefix.lower(), prefix=prefix, block=digest(2500+i),
                             model=model, cap=cap, arm="ED", tokens=16384, lane="escalation",
                             hashes=[digest(20*i+j) for j in range(20)], schemas=[digest(11111)]*20))

    def install(values):
        raw = bs.ranked.wire_bytes(values)
        file.write_bytes(raw)
        file.chmod(0o600)
        monkeypatch.setattr(bs, "AUTHORITY_PIN", sha256(raw).hexdigest())
        return bs.authority_rosters(file, conflict)

    new = install(rows)
    assert len(new) == 39 and new[-1].prefix == "ZDD12"
    for n, reader in enumerate(new):
        assert reader._matches_reasoning({})
        assert not reader._matches_reasoning({"reasoning": {"enabled": False}})
        assert reader.MODEL == (bs.ranked.MUSE_GLIMMER, bs.ranked.MISTRAL_5_NANO,
                                bs.ranked.DEEPSEEK_V41_FLASH_1214)[n % 3]
        assert vault._base_skill_request(new, reader.MODEL, reader.hashes[-1])[0] is reader
    assert not bs.authority_rosters(file, conflict[:-1])
    file.chmod(0o644)
    assert not bs.authority_rosters(file, conflict)
    assert not install(rows[:-1])
    for change in (dict(arm="EQ"), dict(model=bs.ranked.MINI), dict(model=bs.ranked.MISTRAL_5_FLASH),
                   dict(cap=40000), dict(tokens=20000), dict(hashes=rows[-1]["hashes"]),
                   dict(hashes=[conflict[0].hashes[0]] + rows[0]["hashes"][1:])):
        assert not install([dict(rows[0], **change), *rows[1:]])


def test_promise_pairs_only_allow_reviewed_full_reasoning(tmp_path, monkeypatch):
    authority = tuple(bs.Roster("prior" + str(i), f"CD{i}", digest(9000+i), digest(8100), (digest(5000+i),))
                     for i in range(39))
    monkeypatch.setattr(bs, "AUTHORITY_ROSTERS", authority)
    file = tmp_path / "promise"
    rows = []
    for wave in range(13):
        for key, model, cap in bs._STATE_TERMS:
            if key not in "GND":
                continue
            prefix = f"YD{key}{wave:02d}"
            i = len(rows)
            rows.append(dict(ID="base-skills-promise-" + prefix.lower(), prefix=prefix, block=digest(2500+i),
                             model=model, cap=cap, arm="ED", tokens=16384, lane="escalation",
                             hashes=[digest(20*i+j) for j in range(20)], schemas=[digest(11111)]*20))

    def install(values):
        raw = bs.ranked.wire_bytes(values)
        file.write_bytes(raw)
        file.chmod(0o600)
        monkeypatch.setattr(bs, "PROMISE_PIN", sha256(raw).hexdigest())
        return bs.promise_rosters(file, authority)

    new = install(rows)
    assert len(new) == 39 and new[-1].prefix == "YDD12"
    for n, reader in enumerate(new):
        assert reader._matches_reasoning({})
        assert not reader._matches_reasoning({"reasoning": {"enabled": False}})
        assert reader.MODEL == (bs.ranked.MUSE_GLIMMER, bs.ranked.MISTRAL_5_NANO,
                                bs.ranked.DEEPSEEK_V41_FLASH_1214)[n % 3]
        assert vault._base_skill_request(new, reader.MODEL, reader.hashes[-1])[0] is reader
    assert not bs.promise_rosters(file, authority[:-1])
    file.chmod(0o644)
    assert not bs.promise_rosters(file, authority)
    assert not install(rows[:-1])
    for change in (dict(arm="EQ"), dict(model=bs.ranked.MINI), dict(model=bs.ranked.MISTRAL_5_FLASH),
                   dict(cap=40000), dict(tokens=20000), dict(hashes=rows[-1]["hashes"]),
                   dict(hashes=[authority[0].hashes[0]] + rows[0]["hashes"][1:])):
        assert not install([dict(rows[0], **change), *rows[1:]])
