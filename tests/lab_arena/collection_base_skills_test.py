"""Only hashes and made-up data. No private prompts, answer keys or provider requests."""
import dataclasses
from hashlib import sha256
import json
from pathlib import Path

import pytest

from lab_arena import collection_base_skills as skills, collection_scorecard as cards
from lab_arena.collection_experiment import load_experiment
from lab_arena.ranked_campaign import MINI, digest, wire_bytes
from scripts import collection_scorecard as planner
from scripts.collection_queue_receipts import review


def test_disjoint_mini_wave_receipts(tmp_path):
    receipts, digests = [], set()
    for r in skills.LEGACY_ROSTERS:
        spec = load_experiment(json.loads(json.dumps(r.manifest())), "")
        assert spec.batch_id == r.batch_id() and cards.roster_for(spec.batch_id) is r
        assert spec.routes == {MINI: "primeintellect/flex"}
        assert len(spec.slots) == len(r.slot_hashes()) == len(r.request_index()) == 10
        assert len(digests.intersection(r.slot_hashes())) == 0
        digests.update(r.slot_hashes())
        for start, count in ((0, 2), (2, 8)):
            path = tmp_path / f"{r.prefix}-{start}.json"
            result = planner.plan(spec, start, path)
            assert result["selected_slots"] == count
            assert result["selected_cap_microusd"] == count * 5000
            receipts.append(path)
        for slot, (case, arm, repeat) in enumerate(spec.slots):
            job = dict(batch_id=spec.batch_id, mode="live", slot=slot, harness_commit=r.SOURCE,
                       scenario_id=case["scenario_id"], model=arm["model"], budget_microusd=arm["budget_microusd"])
            assert repeat == 1 and arm["model"] == MINI and "reasoning_effort" not in arm
            assert r.request_index()[MINI, r.slot_hashes()[slot]] == (case["scenario_id"], r.schema_hash)
            cards.assigned(spec, job)
            for patch in (dict(slot=True), dict(slot=(slot+1) % 10), dict(model=cards.MODEL),
                          dict(harness_commit="0"*40), dict(budget_microusd=cards.CAP_MICROUSD)):
                with pytest.raises(ValueError):
                    cards.assigned(spec, dict(job, **patch))
        bad = r.manifest()
        bad["arms"][0]["reasoning_effort"] = "low"
        with pytest.raises(ValueError):
            load_experiment(bad, "")
    assert len(digests) == 20
    assert review(receipts)["max_spend_microusd"] == 100000
    with pytest.raises(ValueError):
        review(receipts * 2)


def test_install_and_validate_before_claim(tmp_path):
    source = tmp_path / "input"
    source.mkdir()
    inputs = tmp_path / "installed"
    rows = [dict(id=f"{n:02d}", request={"fixture": n}) for n in range(10)]
    raw = b"".join(wire_bytes(row) + b"\n" for row in rows)
    (source / "requests.jsonl").write_bytes(raw)
    r = dataclasses.replace(skills.QUALIFICATION, BLOCK_SHA=sha256(raw).hexdigest(),
                            hashes=tuple(digest(row["request"]) for row in rows))
    planner.install(source, inputs, r)
    assert r.installed(inputs) == rows
    (r.inputs_directory(inputs) / "requests.jsonl").write_bytes(raw + b" ")
    with pytest.raises(ValueError):
        r.installed(inputs)
    for current in skills.ROSTERS:
        with pytest.raises(ValueError):
            planner.install(source, inputs, current)


def test_decision_shape_only():
    def response(content, stop="stop"):
        return {"choices": [dict(message=dict(role="assistant", content=content), finish_reason=stop)]}

    good = '{"W6b":"B","W6a":"D"}'
    assert skills.WORKFLOW.parse(response(good)) == json.loads(good)
    for body in [response(good, "length"), response(good.replace('"D"', '"A","W6a":"D"')),
                 response('{"W6a":"A"}'), response(good.replace('"B"', '"AB"'))]:
        with pytest.raises(ValueError):
            skills.WORKFLOW.parse(body)
    with pytest.raises(ValueError):
        skills.QUALIFICATION.parse(response(good))


@pytest.mark.parametrize("cohort,wire_count,cap", [
    (skills.DOMAIN_ROSTERS, 260, 3_540_000),
    (skills.DECISION_ROSTERS, 350, 195_000),
    (skills.BOUNDARY_ROSTERS, 510, 1_180_000),
])
def test_domain_rosters_bind_all_slots_and_caps(tmp_path, cohort, wire_count, cap):
    from lab_arena import ranked_campaign as ranked
    from lab_arena.collection_broker import batch_versions

    limits = {
        "A134": (ranked.MINI, 1000), "A129": (ranked.LUNA, 4500),
        "A132": (ranked.QWEN27B, 12000), "A099": (ranked.DEEPSEEK_V4_PRO, 20000),
        "A121": (ranked.MISTRAL_LARGE_4, 18000), "A125": (ranked.KIMI_K31_PRO, 32500),
        "A097": (ranked.OPUS, 29000), "A135": (ranked.MINI, 1000),
    }
    receipts = []
    prior = skills.LEGACY_ROSTERS
    lanes = ("research", "messaging", "workflow_struct")
    if cohort is skills.DECISION_ROSTERS:
        prior += skills.DOMAIN_ROSTERS
        limits = {name: limits[name] for name in ("A134", "A135", "A129")}
    elif cohort is skills.BOUNDARY_ROSTERS:
        prior += skills.DOMAIN_ROSTERS + skills.DECISION_ROSTERS + skills.MOPD_ROSTERS
        lanes = ("workflow_struct",)
    seen = {h for old in prior for h in old.hashes}
    all_pairs = {(arm, lane) for arm in limits for lane in lanes}
    for r in cohort:
        all_pairs.remove((r.arm, r.lane))
        assert (r.MODEL, r.CAP_MICROUSD) == limits[r.arm]
        assert batch_versions(r.ROUTES) == {r.MODEL: ranked.REVISIONS[r.MODEL]}
        assert ranked.gtm_workflow_max_tokens(r.MODEL) == r.MAX_TOKENS
        manifest = r.manifest()
        settings = manifest["arms"][0]
        assert settings["reasoning"] == ("off" if r.arm == "A135" else "default")
        spec = load_experiment(json.loads(json.dumps(manifest)), "")
        assert r is cards.roster_for(spec.batch_id)
        assert len(r.RESPONSE_SCHEMA_HASHES) == (10 if r.lane == "workflow_struct" else 1)
        assert len(spec.slots) == len(r.hashes) == len(r.request_index()) == 10
        for i, wire in enumerate(r.hashes):
            assert wire not in seen
            seen.add(wire)
            assert r.request_index()[r.MODEL, wire] == (r.scenario_for(i), r.schema_for(i))
            job = dict(batch_id=spec.batch_id, mode="live", slot=i, harness_commit=r.SOURCE,
                       scenario_id=r.scenario_for(i), model=r.MODEL, budget_microusd=r.CAP_MICROUSD)
            cards.assigned(spec, job)
            with pytest.raises(ValueError):
                cards.assigned(spec, dict(job, budget_microusd=r.CAP_MICROUSD+1))
        for start, count in ((0, 2), (2, 8)):
            path = tmp_path / f"{r.prefix}-{start}.json"
            summary = planner.plan(spec, start, path)
            assert summary["selected_slots"] == count
            assert summary["selected_cap_microusd"] == count*r.CAP_MICROUSD
            receipts.append(path)
        settings["reasoning"] = "low"
        with pytest.raises(ValueError):
            load_experiment(manifest, "")
    assert not all_pairs and len(seen) == wire_count
    assert review(receipts)["max_spend_microusd"] == cap


def test_domain_parser_rejects_coercions_and_duplicate_fields():
    def response(raw):
        return {"choices": [dict(message=dict(role="assistant", content=raw), finish_reason="stop")]}

    research, messaging, workflow = skills.DOMAIN_ROSTERS[:3]
    for roster, fields, patch in [
        (research, dict(target_leaders=[], deployment_status="x", tier_comparison="y"),
         dict(target_leaders=["a", "a"])),
        (messaging, dict(unproven_sentence="x", weakness_diagnosis="y", stalled_action="z",
                         selected_slot="w", booked=False), dict(booked=0)),
        (workflow, dict(outcome_mode="x", selected_bands=["one"], size_band_widens=True,
                        selected_tool="z", trigger_event="a", fallback_when_linkedin_unavailable="b"),
         dict(selected_bands=[])),
    ]:
        assert roster.parse(response(json.dumps(fields))) == fields
        for invalid in (json.dumps(dict(fields, **patch)), json.dumps(dict(fields, extra=True)),
                        json.dumps(fields)[:-1] + ',"' + next(iter(fields)) + '":"duplicate"}'):
            with pytest.raises(ValueError):
                roster.parse(response(invalid))


def test_mopd_calibration_requests_and_scopes(tmp_path):
    from lab_arena.collection_gtm_workflows import RESPONSE_SCHEMA_SHA256

    previous = {h for r in skills.ROSTERS if r not in skills.MOPD_ROSTERS for h in r.hashes}
    hashes = set()
    receipts = []
    assert len(skills.MOPD_ROSTERS) == 8
    for r in skills.MOPD_ROSTERS:
        assert r.arm == "A135" and not r.lane and r.MODEL == MINI
        assert r.RESPONSE_SCHEMA_HASHES == {RESPONSE_SCHEMA_SHA256}
        assert r.ROUTES == {MINI: "primeintellect/flex"}
        assert r.MAX_TOKENS == 4096 and r.CAP_MICROUSD == 1000
        manifest = r.manifest()
        assert manifest["arms"][0]["reasoning"] == "off"
        spec = load_experiment(json.loads(json.dumps(manifest)), "")
        assert cards.roster_for(spec.batch_id) is r
        assert len(r.request_index()) == len(spec.slots) == len(r.hashes) == 10
        hashes.update(r.hashes)
        for start, count in ((0, 2), (2, 8)):
            path = tmp_path / f"{r.prefix}-{start}.json"
            summary = planner.plan(spec, start, path)
            assert summary["selected_slots"] == count
            assert summary["selected_cap_microusd"] == count * 1000
            receipts.append(path)
        manifest["arms"][0]["reasoning"] = "default"
        with pytest.raises(ValueError):
            load_experiment(manifest, "")
    assert len(hashes) == 80 and hashes.isdisjoint(previous)
    assert review(receipts)["max_spend_microusd"] == 80_000


def test_challenge_windows_and_identity():
    from lab_arena import ranked_campaign as ranked
    from lab_arena.collection_broker import batch_versions

    all_hashes = [h for r in skills.ADMITTED_ROSTERS for h in r.hashes]
    assert len(all_hashes) == len(set(all_hashes))
    cohort = skills.CHALLENGE_ROSTERS
    assert len(cohort) == 24
    assert {(r.MODEL, r.lane) for r in cohort} == {
        (m, lane) for m in (ranked.MINI, ranked.SONNET, ranked.HAIKU, ranked.SOL_6,
                            ranked.LUNA, ranked.MISTRAL_LARGE_4)
        for lane in ("", "research", "messaging", "workflow_struct")
    }
    scopes = []
    for r in cohort:
        spec = load_experiment(json.loads(json.dumps(r.manifest())), "")
        assert cards.roster_for(spec.batch_id) is r
        assert batch_versions(r.ROUTES) == {r.MODEL: ranked.REVISIONS[r.MODEL]}
        assert r.MODEL != ranked.SOL
        assert len(r.hashes) == len(spec.slots) == 10
        for start, n in ((0, 2), (2, 8)):
            receipt = planner.plan(spec, start)
            assert receipt["selected_slots"] == n
            assert receipt["selected_cap_microusd"] == n * r.CAP_MICROUSD
            scopes.append(receipt["scope_sha256"])
    assert len(set(scopes)) == 48
    assert sum(r.CAP_MICROUSD * 10 for r in cohort) == 3_400_000


def test_challenge_routes_remain_scoped():
    from lab_arena import ranked_campaign as ranked, collection_vault as vault
    from lab_arena.collection_broker import batch_versions

    for model, route in ranked.SKILL_ROUTES.items():
        assert model not in ranked.ALL_ROUTES
        assert ranked.provider_policy(model)["only"] == [route]
        assert ranked.provider_policy(model)["zdr"]
        assert ranked.provider_policy(model)["allow_fallbacks"] is False
        with pytest.raises(ValueError):
            batch_versions({model: "unregistered"})
        with pytest.raises(ValueError):
            vault.route_prices(model, "unregistered", 0)
        tier = {"min_prompt_tokens": 100000, "prompt": "0.001", "completion": "0.0000025"}
        endpoint = dict(supported_parameters=list(ranked.REQUIRED_PARAMETERS),
                        pricing=dict(prompt="0.0000001", completion="0.0000005", overrides=[tier]))
        with pytest.raises(ValueError):
            ranked.validate_catalog(model, endpoint)
        tier.update(prompt="0.0000005")
        ranked.validate_catalog(model, endpoint)
        tier.update(unreviewed=True)
        with pytest.raises(ValueError):
            ranked.validate_catalog(model, endpoint)


def test_fragment_audit_requests_and_scopes(tmp_path):
    retired = skills.FRAGMENT_ROSTERS + skills.FRAGMENT_RETRY_ROSTERS
    previous = {h for r in skills.ROSTERS if r not in retired for h in r.hashes}
    hashes = set()
    receipts = []
    assert len(skills.FRAGMENT_ROSTERS) == 8
    for r in skills.FRAGMENT_ROSTERS:
        assert r.arm == "A135" and r.lane == "fragment" and r.MODEL == MINI
        assert r.RESPONSE_SCHEMA_HASHES == {"7a202f6e00c2bf11c01edda9e36429e541686fe1f7d5e0c823d22e133ff04bbf"}
        assert r.SOURCE == "220a85a11c8417f822994b8a8262d6d72b2f4742"
        assert r.ROUTES == {MINI: "primeintellect/flex"}
        assert r.MAX_TOKENS == 4096 and r.CAP_MICROUSD == 1000
        manifest = r.manifest()
        assert manifest["arms"][0]["reasoning"] == "off"
        spec = load_experiment(json.loads(json.dumps(manifest)), "")
        assert cards.roster_for(spec.batch_id) is r
        assert len(r.request_index()) == len(spec.slots) == len(r.hashes) == 10
        hashes.update(r.hashes)
        for start, count in ((0, 2), (2, 8)):
            path = tmp_path / f"{r.prefix}-{start}.json"
            summary = planner.plan(spec, start, path)
            assert summary["selected_slots"] == count
            assert summary["selected_cap_microusd"] == count * 1000
            receipts.append(path)
        def response(content, finish_reason="stop"):
            return {"choices": [dict(message=dict(role="assistant", content=content), finish_reason=finish_reason)]}
        assert r.parse(response('{"fragment":"one factual sentence"}')) == {"fragment": "one factual sentence"}
        for invalid in ('{"fragment":7}', '{"fragment":"x","extra":"y"}',
                        '{"fragment":"x","fragment":"y"}'):
            with pytest.raises(ValueError):
                r.parse(response(invalid))
        manifest["arms"][0]["reasoning"] = "default"
        with pytest.raises(ValueError):
            load_experiment(manifest, "")
    assert len(hashes) == 80 and hashes.isdisjoint(previous)
    reviewed = review(receipts)
    assert reviewed["max_spend_microusd"] == 80_000
    migration = (Path(__file__).parents[2] / "scripts" / "996-base-skill-fragment-rosters.sql").read_text()
    assert all(migration.count(scope["scope_sha256"]) == 1 for scope in reviewed["scopes"])


def test_fragment_retry_rosters_reuse_wires_under_new_batches(tmp_path):
    closed, retry = skills.FRAGMENT_ROSTERS, skills.FRAGMENT_RETRY_ROSTERS
    assert skills.CLOSED_ROSTERS == closed
    assert not set(closed) & set(skills.ADMITTED_ROSTERS)
    assert set(retry) <= set(skills.ADMITTED_ROSTERS)
    assert [r.prefix for r in retry] == [f"MR{i}" for i in range(1, 9)]
    receipts = []
    for old, new in zip(closed, retry):
        assert (new.hashes, new.BLOCK_SHA, new.SOURCE, new.MODEL, new.ROUTES, new.MAX_TOKENS,
                new.CAP_MICROUSD, new.lane, new.arm, new.RESPONSE_SCHEMA_HASHES) == (
            old.hashes, old.BLOCK_SHA, old.SOURCE, old.MODEL, old.ROUTES, old.MAX_TOKENS,
            old.CAP_MICROUSD, old.lane, old.arm, old.RESPONSE_SCHEMA_HASHES)
        assert new.ID == old.ID + "-r2" and new.batch_id() != old.batch_id()
        spec = load_experiment(json.loads(json.dumps(new.manifest())), "")
        assert cards.roster_for(spec.batch_id) is new and cards.roster_for(old.batch_id()) is old
        for start, count in ((0, 2), (2, 8)):
            path = tmp_path / f"{new.prefix}-{start}.json"
            assert planner.plan(spec, start, path)["selected_cap_microusd"] == count * 1000
            receipts.append(path)
    reviewed = review(receipts)
    # Each card (MR1-MR4 rank 9, MR5-MR8 rank 10) is 40 requests at most $0.04 of subnet emissions.
    assert reviewed["max_spend_microusd"] == 80_000
    migration = (Path(__file__).parents[2] / "scripts" / "998-base-skill-fragment-retry-rosters.sql").read_text()
    assert all(migration.count(scope["scope_sha256"]) == 1 for scope in reviewed["scopes"])
    assert all(migration.count(r.batch_id()) == 1 for r in retry)
    assert all(migration.count(r.batch_id()) == 1 for r in closed)
