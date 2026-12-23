"""Invented openings only. A reviewed candidate still cannot issue a single job."""
from hashlib import sha256
import json

import pytest

from scripts import collection_contact_pilot as p


def h(data):
    return sha256(data).hexdigest()


def record():
    rows, ids = [], []
    for writer in "AB":
        for family in ("P10", "P9"):
            for i in range(1, 67):
                cid = f"{writer}-{family}-{i:03}"
                unit = p.CARD + ":" + cid
                rows.append(dict(unit=unit, scenario_id="CI1-" + cid, task_sha256=h(unit.encode()),
                                 initial_messages_sha256=h(cid.encode()), action_schema_sha256=h(b"test")))
                if i <= 5:
                    ids.append(cid)
    return dict(card=p.CARD, tasks_sha256=p.TASKS, manifest_sha256=p.MANIFEST,
                harness_commit=p.bank.CLEAR_HARNESS_COMMIT, cases=rows,
                pilot_units=[p.CARD + ":" + cid for cid in ids],
                pilot_sha256=h((json.dumps(ids, separators=(",", ":")) + "\n").encode()))


def test_private_native_receipts_do_not_grant_access(tmp_path):
    file, out = tmp_path / "record", tmp_path / "review"
    data = record()
    raw = json.dumps(data).encode()
    p.receipts._publish(file, raw)
    with pytest.raises(ValueError, match="reviewed bytes"):
        p.prepare(file, "a" * 64, out)
    assert not out.exists()
    result = p.prepare(file, h(raw), out)
    assert result["slots"] == 80 and result["max_spend_microusd"] == 19_000_000
    assert all(path.stat().st_mode & 0o077 == 0 for path in (out, *out.iterdir()))
    registry = (out / "p_panel_cases_clear.json").read_bytes()
    assert p.bank._checked_clear(json.loads(registry))["cases"] == data["cases"]
    assert result["cases_sha256"] == h(registry)
    hashes = [h(registry)]
    assert list(p.ARMS) == ["ci1_sonnet", "ci1_kimi", "ci1_pro", "ci1_opus"]
    expected = [p.bank.scenario_id(unit) for unit in data["pilot_units"]]
    seen = set()
    for stage, (model, _) in p.ARMS.items():
        slots = []
        for scope, size in (("canary", 2), ("remainder", 18)):
            raw = (out / f"{stage}-{scope}.json").read_bytes()
            hashes.append(h(raw))
            doc = json.loads(raw)
            assert doc["scope"] == f"{p.CARD}-{stage}-{scope}"
            assert len(doc["slots"]) == size
            slots.extend(doc["slots"])
        assert len({s[0] for s in slots}) == 1
        for i, (_, slot, scenario, arm, repeat, cap) in enumerate(slots):
            assert (slot, scenario, arm, repeat) == (i, expected[i], model, 1)
            assert cap == (500_000 if stage == "ci1_opus" else 150_000)
            seen.add((scenario, arm))
        assert stage not in p.spec.ALL_STAGES and stage not in p.spec.NAMED_STAGES
        with pytest.raises(ValueError):
            p.spec.plan(stage)
    assert len(seen) == 80 and not p.bank.manifest("clear")["cases"]
    assert h("".join(hashes).encode()) == result["pilot_receipts_sha256"]
    with pytest.raises(FileExistsError):
        p.prepare(file, h(file.read_bytes()), out)


@pytest.mark.parametrize("change", [
    lambda d: d.update(card="contact-independent-v2"),
    lambda d: d.update(tasks_sha256="d" * 64),
    lambda d: d.update(manifest_sha256="e" * 64),
    lambda d: d.update(harness_commit="a" * 40),
    lambda d: d.update(pilot_sha256="a" * 64),
    lambda d: d["pilot_units"].reverse(),
    lambda d: d["pilot_units"].__setitem__(4, d["cases"][5]["unit"]),
    lambda d: d["cases"].pop(),
    lambda d: d["cases"].reverse(),
    lambda d: d["cases"].__setitem__(1, d["cases"][0]),
    lambda d: d["cases"][0].update(action_schema_sha256=next(iter(p.bank.action_schema_hashes()))),
    lambda d: d["cases"][1].update(initial_messages_sha256=d["cases"][0]["initial_messages_sha256"]),
    lambda d: d["cases"][0].update(initial_messages_sha256=next(iter(p.bank.by_initial_hash()))),
    lambda d: d["cases"][0].update(task_sha256="z" * 64),
    lambda d: d["cases"][0].update(scenario_id="CI2-A-P10-001"),
    lambda d: d["cases"][0].update(unit=p.CARD + ":C-P9-001"),
    lambda d: d["cases"][0].update(task="extra"),
])
def test_reject_inconsistent_records_even_if_hash_matches(change):
    data = record()
    change(data)
    raw = json.dumps(data).encode()
    with pytest.raises(ValueError):
        p.candidate(raw, h(raw))


def test_unavailable_last_route_leaves_no_partial_output(tmp_path, monkeypatch):
    raw = json.dumps(record()).encode()
    p.receipts._publish(tmp_path / "record", raw)
    live = p.campaign.live_routes
    monkeypatch.setattr(p.campaign, "live_routes", lambda model: () if model == p.route.OPUS else live(model))
    with pytest.raises(ValueError, match="unavailable"):
        p.prepare(tmp_path / "record", h(raw), tmp_path / "review")
    assert not (tmp_path / "review").exists()


def test_reject_ambiguous_and_already_registered(monkeypatch):
    raw = json.dumps(record()).encode()
    ambiguous = b'{"card":"different",' + raw[1:]
    with pytest.raises(ValueError):
        p.candidate(ambiguous, h(ambiguous))
    monkeypatch.setitem(p.bank.manifest("clear")["tasks_sha256"], p.CARD, p.TASKS)
    with pytest.raises(ValueError, match="reconcile"):
        p.candidate(raw, h(raw))


def test_registration_checks_existing_bytes_and_both_independent_pins(tmp_path, monkeypatch):
    raw = json.dumps(record()).encode()
    out = tmp_path / "review"
    p.receipts._publish(tmp_path / "record", raw)
    pins = p.prepare(tmp_path / "record", h(raw), out)
    with pytest.raises(ValueError, match="unverified pilot registry"):
        p.registration_receipts(out)
    monkeypatch.setattr(p, "REGISTRY_SHA256", pins["cases_sha256"])
    with pytest.raises(ValueError, match="unverified pilot scope set"):
        p.registration_receipts(out)
    monkeypatch.setattr(p, "RECEIPTS_SHA256", pins["pilot_receipts_sha256"])
    paths = [out / f"{stage}-{scope}.json" for stage in p.ARMS for scope in ("canary", "remainder")]
    original = tuple(path.read_bytes() for path in paths)
    assert p.registration_receipts(out) == original
    for path, data in zip(paths, original):
        path.write_bytes(data + b" ")
        with pytest.raises(ValueError, match="native roster"):
            p.registration_receipts(out)
        path.write_bytes(data)
    paths[0].chmod(0o644)
    with pytest.raises(ValueError, match="regular private file"):
        p.registration_receipts(out)
    paths[0].chmod(0o600)
    out.chmod(0o755)
    with pytest.raises(ValueError, match="private candidate directory"):
        p.registration_receipts(out)
    out.chmod(0o700)
    monkeypatch.setattr(p.spec, "ALL_STAGES", (*p.spec.ALL_STAGES, "ci1_opus"))
    with pytest.raises(ValueError, match="reconcile"):
        p.registration_receipts(out)
