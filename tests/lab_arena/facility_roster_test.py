"""Only invented request commitments. No private registration data in CI."""
from hashlib import sha256

import pytest

from lab_arena import collection_base_skills as skills


def test_facility_catalog_requires_private_exact_bytes(tmp_path, monkeypatch):
    path = tmp_path / "private.json"
    assert skills.facility_rosters(path, ()) == ()
    pin = dict(ID="base-skills-facility-source-f01304", prefix="F01304",
               block="c"*64, schemas=["a"*64], hashes=[sha256(str(i).encode()).hexdigest() for i in range(10)],
               arm="A135", lane="facility_source_packet", model=skills.ranked.MINI, cap=5000, tokens=4096)
    raw = skills.ranked.wire_bytes(pin)
    path.write_bytes(raw)
    path.chmod(0o600)
    assert skills.facility_rosters(path, ()) == ()
    monkeypatch.setattr(skills, "FACILITY_PIN", sha256(raw).hexdigest())
    roster, = skills.facility_rosters(path, ())
    from lab_arena import collection_experiment, collection_vault
    from scripts.collection_evaluation_readiness import _rosters

    catalog = tuple(r for r in skills.ROSTERS if r not in skills.FACILITY_ROSTERS)
    monkeypatch.setattr(skills, "ROSTERS", catalog + (roster,))
    assert tuple(_rosters([roster.batch_id()])) == (roster,)
    assert collection_experiment.load_experiment(roster.manifest(), "").batch_id == roster.batch_id()
    for i, wire in enumerate(pin["hashes"]):
        assert collection_vault._base_skill_request(skills.ROSTERS, roster.MODEL, wire) == (
            roster, (roster.scenario_for(i), roster.schema_for(i)))
    assert roster.slot_hashes() == tuple(pin["hashes"])
    assert roster.ROUTES == {skills.ranked.MINI: "primeintellect/flex"}
    assert skills.facility_rosters(path, (roster,)) == ()
    link = tmp_path / "link"
    link.symlink_to(path)
    assert skills.facility_rosters(link, ()) == ()
    path.chmod(0o644)
    assert skills.facility_rosters(path, ()) == ()
    path.chmod(0o600)
    path.write_bytes(raw + b" ")
    assert skills.facility_rosters(path, ()) == ()
