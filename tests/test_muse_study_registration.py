"""In-memory registration from invented Muse draws. Use native receipts and zero live data."""
from hashlib import sha256
import json

import pytest

from lab_arena import collection_base_skills as skills, ranked_campaign as ranked
from scripts import muse_study_registration as registration, collection_scorecard
from tests.lab_arena.muse_study_test import block, body


def synthetic(pack, sizes=(4, 16, 20, 2), stem="WF"):
    def save(name, data):
        raw = ranked.wire_bytes(data)
        (pack / name).write_bytes(raw)
        (pack / name).chmod(0o600)
        return sha256(raw).hexdigest()

    card = registration.STUDIES[stem]
    blocks = pack / "blocks"
    blocks.mkdir(mode=0o700)
    pins, slots = [], []
    for wave, size in enumerate(sizes):
        requests = [body(stem, j + 1) for j in range(len(slots), len(slots) + size)]
        pin = block(blocks, f"{stem}{wave:03d}", requests)
        (blocks / pin["block"] / "requests.jsonl").chmod(0o600)
        pins.append(pin)
        for h in pin["hashes"]:
            slots.append(dict(slot=len(slots), request_sha256=h, case_id=f"opaque-private-{len(slots)}"))
    save("manifest.json", dict(card=card, blocks=[r["block"] for r in pins], slots=slots))
    return dict(card=card, source="f" * 40, pin=save("rosters.json", pins), count=len(slots), stem=stem)


def test_disabled_windows_match_native_plan(tmp_path, monkeypatch):
    settings = synthetic(tmp_path)
    raw, files, sql = registration.plan(tmp_path, **settings)
    rows = json.loads(raw)["batches"]
    assert [r["slots"] for r in rows] == [4, 16, 20, 2]
    assert len(files) == 7
    rosters = skills.muse_study_rosters(tmp_path / "rosters.json", skills.ROSTERS,
                                       **{k: v for k, v in settings.items() if k != "card"})
    monkeypatch.setattr(skills, "ROSTERS", skills.ROSTERS + rosters)
    for r, row in zip(rosters, rows, strict=True):
        spec = r.load(r.manifest())
        assert row["batch"] == spec.batch_id
        for start, stop in collection_scorecard.windows(r.COUNT):
            native = collection_scorecard.plan(spec, start)
            expected = row["canary" if start == 0 else "held"]
            assert native["selected_slots"] == expected["slot_count"] == stop - start
            assert native["selected_cap_microusd"] == expected["max_spend_microusd"] == (stop - start) * 22500
            raw_file = files[f"{r.prefix}-{start}-{stop}.json"]
            assert native["scope_sha256"] == expected["scope_sha256"] == sha256(raw_file).hexdigest()
    assert sha256(raw).hexdigest() in sql and raw.decode() in sql
    for value in ("opaque-private-", "Synthetic only.", "UPDATE arena_ops.approved_scopes",
                  "collection_dispatch_vault_reservation_v1", "SET enabled", "mistralai/", "primeintellect/"):
        assert value not in sql
    assert "SELECT scope_sha256,purpose,slot_count,max_spend_microusd,false" in sql
    assert "sum(slot_count) FROM pg_temp.eval_muse_windows)<>42\n" in sql
    assert "sum(max_spend_microusd) FROM pg_temp.eval_muse_windows)<>945000" in sql
    assert "FROM pg_temp.eval_muse_windows)<>1228500" in sql
    assert "UNIQUE(batch_id,purpose)" in sql
    assert sql.count("WHERE a.enabled)<>0") == 2


@pytest.mark.parametrize("stem", ["WF", "EO", "IS", "IV", "SP", "TC", "PC", "CL", "EC", "RG", "BN"])
def test_each_study_pins_one_independent_request_pack(tmp_path, stem, monkeypatch):
    # Simulate an unregistered study even on an operator with that private pack installed.
    monkeypatch.setattr(skills, "ROSTERS", tuple(r for r in skills.ROSTERS if r not in skills.MUSE_STUDIES))
    settings = synthetic(tmp_path, sizes=(2,), stem=stem)
    _, files, sql = registration.plan(tmp_path, **settings)
    assert list(files) == [stem + "000-0-2.json"]
    assert "sum(slot_count) FROM pg_temp.eval_muse_windows)<>2\n" in sql
    assert "UPDATE arena_ops.approved_scopes" not in sql and "SET enabled" not in sql
    for other, card in registration.STUDIES.items():
        if other != stem:
            with pytest.raises(ValueError, match="invalid study"):
                registration.plan(tmp_path, **(settings | dict(card=card)))
    for change in [dict(card="other-card"), dict(card="x' OR true --"), dict(source="bad"),
                   dict(pin="0" * 64), dict(count=3), dict(stem="ZZ")]:
        with pytest.raises(ValueError):
            registration.plan(tmp_path, **(settings | change))


def test_private_roster_and_receipts_are_rechecked_before_render(tmp_path, capsys, monkeypatch):
    settings = synthetic(tmp_path, sizes=(4,))
    out = tmp_path / "proposal"
    command = [str(tmp_path), "--out", str(out)] + [
        arg for key, value in settings.items() for arg in ["--" + key, str(value)]]
    registration.main(command)
    summary = json.loads(capsys.readouterr().out)
    assert summary["enabled"] == 0
    assert summary["max_spend_microusd"] == 90000 and summary["max_target_microusd"] == 117000
    assert not (out / "registration.sql").exists()
    assert all(not p.stat().st_mode & 0o077 for p in out.iterdir())
    with pytest.raises(SystemExit):
        registration.main(command)
    with pytest.raises(SystemExit):
        registration.main(command + ["--expected-review", "f" * 64])
    # Inspect only the bytes passed to the writer. Keep the SQL candidate in memory.
    saved = {}
    with monkeypatch.context() as changes:
        changes.setattr(registration.receipts, "_publish", saved.__setitem__)
        registration.main(command + ["--expected-review", summary["review_sha256"]])
    assert {path.name: sha256(data).hexdigest() for path, data in saved.items()} == {
        "registration.sql": summary["sql_sha256"]}
    receipt = out / "WF000-0-2.json"
    receipt.write_bytes(receipt.read_bytes() + b" ")
    with pytest.raises(SystemExit):
        registration.main(command + ["--expected-review", summary["review_sha256"]])
    assert not (out / "registration.sql").exists()
    data = next((tmp_path / "blocks").glob("*/requests.jsonl"))
    data.write_bytes(data.read_bytes() + b" ")
    with pytest.raises(ValueError, match="block digest"):
        registration.plan(tmp_path, **settings)


def test_private_slot_swap_and_changed_template_block_generation(tmp_path, monkeypatch):
    settings = synthetic(tmp_path, sizes=(4,))
    with monkeypatch.context() as change:
        change.setattr(registration, "TEMPLATE", tmp_path / "manifest.json")
        with pytest.raises(ValueError, match="template"):
            registration.plan(tmp_path, **settings)
    path = tmp_path / "manifest.json"
    doc = json.loads(path.read_bytes())
    doc["slots"].reverse()
    path.write_bytes(ranked.wire_bytes(doc))
    with pytest.raises(ValueError, match="manifest"):
        registration.plan(tmp_path, **settings)


def test_seed_must_match_the_order_even_with_consistent_wire_hashes(tmp_path, monkeypatch):
    original = body
    with monkeypatch.context() as changes:
        changes.setitem(globals(), "body", lambda stem, draw: dict(original(stem, draw), seed=draw))
        settings = synthetic(tmp_path, sizes=(2,))
    with pytest.raises(ValueError, match="unregistered draw"):
        registration.plan(tmp_path, **settings)


@pytest.mark.parametrize("migration,stem,waves", [(1202, "IS", 128), (1204, "IV", 96), (1206, "SP", 128), (1208, "EO", 96)])
def test_committed_muse_scopes_are_disabled(migration, stem, waves):
    from pathlib import Path

    path, = (Path(__file__).resolve().parents[1] / "scripts").glob(f"{migration}-*.sql")
    sql = path.read_text()
    _, text, _ = sql.split("$pins$")
    raw = text.encode()
    data = json.loads(raw)
    count = 20 * waves
    assert data["source"] == getattr(skills, f"MUSE_{stem}_SOURCE")
    assert data["roster"] == getattr(skills, f"MUSE_{stem}_PIN")
    assert data["card"] == registration.STUDIES[stem]
    assert data["stem"] == stem and data["status"] == "review_only"
    assert len(data["batches"]) == waves
    assert sql == registration._disabled_sql(raw, data["card"], stem, data["source"], count, waves, 2 * waves)
    assert "UPDATE arena_ops.approved_scopes" not in sql and "SET enabled" not in sql
    grants, jobs = set(), set()
    installed = getattr(skills, f"MUSE_{stem}_ROSTERS")
    for j, row in enumerate(data["batches"]):
        assert row["prefix"] == f"{stem}{j:03d}" and row["slots"] == 20
        assert row["route"] == "deepinfra/fp4" and row["model"] == "meta/muse-glimmer-1.5"
        for name, start, stop in (("canary", 0, 2), ("held", 2, 20)):
            w = row[name]
            assert [w["start"], w["stop"], w["slot_count"]] == [start, stop, stop-start]
            assert w["max_spend_microusd"] == (stop-start)*22500
            grants.add(w["scope_sha256"])
            jobs.update((row["batch"], k) for k in range(start, stop))
            if installed:
                spec = installed[j].load(installed[j].manifest())
                assert spec.batch_id == row["batch"]
                assert collection_scorecard.plan(spec, start)["scope_sha256"] == w["scope_sha256"]
    assert len(grants) == 2 * waves and len(jobs) == count


def test_qs_plan_has_only_the_three_disabled_windows(tmp_path, monkeypatch):
    monkeypatch.setattr(skills, "ROSTERS", tuple(r for r in skills.ROSTERS if r not in skills.MUSE_STUDIES))
    settings = synthetic(tmp_path,sizes=(2,18),stem="QS")
    raw, files, sql = registration.plan(tmp_path,**settings)
    assert settings["card"] == "glimmer-source-qualification-2026-12-26"
    assert [r["slots"] for r in json.loads(raw)["batches"]] == [2,18]
    assert list(files) == ["QS000-0-2.json", "QS001-0-2.json", "QS001-2-18.json"]
    assert "UPDATE arena_ops.approved_scopes" not in sql and "SET enabled" not in sql
    with pytest.raises(ValueError, match="invalid study"):
        registration.plan(tmp_path,**dict(settings,card=registration.STUDIES["WF"]))


def test_qs_rejects_same_total_with_other_boundaries(tmp_path, monkeypatch):
    monkeypatch.setattr(skills, "ROSTERS", tuple(r for r in skills.ROSTERS if r not in skills.MUSE_STUDIES))
    settings = synthetic(tmp_path, sizes=(4, 16), stem="QS")
    with pytest.raises(ValueError, match="QS requires"):
        registration.plan(tmp_path, **settings)


def test_exact_contract_roster_is_registration_only():
    test_committed_muse_scopes_are_disabled(1238, "CL", 30)
