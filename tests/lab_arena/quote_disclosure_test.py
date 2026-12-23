"""Invented commitments only. No case data, assignment or authority."""
from hashlib import sha256

import pytest

from lab_arena import collection_base_skills as skills
from lab_arena import collection_experiment, collection_vault
from scripts.collection_evaluation_readiness import _rosters


def key(i):
    return sha256(str(i).encode()).hexdigest()


def pins():
    return [
        dict(ID=f"base-skills-contrast-qd{i:02d}-d424", prefix=f"QD{i:02d}", model=skills.ranked.MINI,
             arm="D424", lane="contrast", cap=5000, tokens=8192, block=key(-i-1),
             hashes=[key(i*10+j) for j in range(10)], schemas=[key(i*10+j+480) for j in range(10)])
        for i in range(48)
    ]


def test_only_the_exact_private_file_is_loaded(tmp_path, monkeypatch):
    path = tmp_path / "rosters.json"
    assert skills.disclosure_rosters(path, ()) == ()
    raw = skills.ranked.wire_bytes(pins())
    path.write_bytes(raw)
    path.chmod(0o600)
    assert skills.disclosure_rosters(path, ()) == ()
    monkeypatch.setattr(skills, "DISCLOSURE_PIN", sha256(raw).hexdigest())
    values = skills.disclosure_rosters(path, ())
    assert len(values) == 48
    assert skills.disclosure_rosters(path, (values[27],)) == ()
    link = tmp_path / "other"
    link.symlink_to(path)
    assert skills.disclosure_rosters(link, ()) == ()
    path.chmod(0o644)
    assert skills.disclosure_rosters(path, ()) == ()
    path.chmod(0o600)
    path.write_bytes(raw + b" ")
    assert skills.disclosure_rosters(path, ()) == ()
    catalog = tuple(r for r in skills.ROSTERS if r not in skills.DISCLOSURE_ROSTERS)
    monkeypatch.setattr(skills, "ROSTERS", catalog + values)
    assert set(_rosters([v.batch_id() for v in values[:2]])) == set(values[:2])
    for i, v in enumerate(values):
        assert v.COUNT == 10 and v.ROUTES == {skills.ranked.MINI: "primeintellect/flex"}
        assert v.CAP_MICROUSD == 5000 and v.MAX_TOKENS == 8192
        assert collection_experiment.load_experiment(v.manifest(), "").batch_id == v.batch_id()
        for j in (0, 9):
            assert collection_vault._base_skill_request(skills.ROSTERS, v.MODEL, key(10*i+j)) == (
                v, (v.scenario_for(j), key(480+10*i+j)))


@pytest.mark.parametrize("column,value", [
    ("cap", 5001), ("model", "other"), ("arm", "A135"), ("tokens", 4096),
    ("lane", "sales_writing"), ("prefix", "QD01"), ("block", key(-2)),
    ("hashes", [key(1)] * 10), ("schemas", [key(4)]),
])
def test_reject_entire_mixed_roster(tmp_path, monkeypatch, column, value):
    rows = pins()
    rows[0][column] = value
    raw = skills.ranked.wire_bytes(rows)
    path = tmp_path / "rosters.json"
    path.write_bytes(raw)
    path.chmod(0o600)
    monkeypatch.setattr(skills, "DISCLOSURE_PIN", sha256(raw).hexdigest())
    assert skills.disclosure_rosters(path, ()) == ()
