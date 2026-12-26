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

    all_hashes = [h for r in skills.ROSTERS for h in r.hashes]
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


@pytest.mark.parametrize("advocacy", (False, True))
def test_private_wording_rosters(tmp_path, monkeypatch, advocacy):
    load = skills.advocacy_rosters if advocacy else skills.wording_rosters
    cohort = skills.ADVOCACY_ROSTERS if advocacy else skills.WORDING_ROSTERS
    pin_name = "ADVOCACY_PIN" if advocacy else "WORDING_PIN"
    base = skills.FRAGMENT_ROSTERS[0]
    path = tmp_path / "private.json"
    existing = tuple(r for r in skills.ROSTERS if r not in cohort)
    assert not load(path, existing)
    pins = [dict(ID=f"base-skills-mini-fragment-{i}-a135", prefix=f"MF{i}",
                 block=digest([i]), hashes=[digest([i, j]) for j in range(10)],
                 schemas=[base.schema_hash], lane="fragment", arm="A135", cap=1000,
                 tokens=4096, model=MINI) for i in (range(13, 17) if advocacy else range(9, 13))]

    def packed(rows):
        raw = wire_bytes(rows)
        path.write_bytes(raw)
        path.chmod(0o600)
        monkeypatch.setattr(skills, pin_name, sha256(raw).hexdigest())
        return load(path, existing)

    rosters = packed(pins)
    assert len(rosters) == 4
    assert not load(path, existing + rosters)
    path.chmod(0o644)
    assert not load(path, existing)
    path.chmod(0o600)
    path.write_bytes(wire_bytes(pins) + b" ")
    assert not load(path, existing)
    assert not packed(pins[:3])
    for change in [dict(cap=1001), dict(schemas=[digest("other")]), dict(hashes=pins[1]["hashes"]),
                   dict(prefix="MF1"), dict(block=base.BLOCK_SHA), dict(tokens=8192)]:
        assert not packed([dict(pins[0], **change), *pins[1:]])
    monkeypatch.setattr(skills, "ROSTERS", existing + rosters)
    receipts = []
    for pin, r in zip(pins, rosters):
        proposed = dataclasses.replace(base, ID=pin["ID"], prefix=pin["prefix"],
                                       BLOCK_SHA=pin["block"], hashes=tuple(pin["hashes"]))
        assert r.manifest() == proposed.manifest()
        spec = load_experiment(r.manifest(), "")
        for start, size in ((0, 2), (2, 8)):
            receipt = tmp_path / f"{r.prefix}-{start}.json"
            scope = planner.plan(spec, start, receipt)
            assert scope["selected_slots"] == size
            receipts.append(receipt)
    assert review(receipts)["max_spend_microusd"] == 40000


def test_fragment_audit_requests_and_scopes(tmp_path):
    previous = {h for r in skills.ROSTERS if r not in skills.FRAGMENT_ROSTERS for h in r.hashes}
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


def test_contrast_scopes_and_cost(tmp_path):
    panels = {d + n for d in "QRMW" for n in "1234"}
    _verify_scopes(tmp_path, skills.CONTRAST_ROSTERS, "contrast", "V", panels,
                   2048, "999-base-skill-contrast-rosters.sql", 49_390_000)


def test_workflow_scopes_and_cost(tmp_path):
    panels = {"D0"} | {d + n for d in "ROQC" for n in "12"}
    _verify_scopes(tmp_path, skills.WORKFLOW_ROSTERS, "workflow_ops", "X", panels,
                   4096, "1003-base-skill-workflow-rosters.sql", 43_600_000)
    assert sum(10 * ((13 * r.CAP_MICROUSD + 9) // 10) for r in skills.WORKFLOW_ROSTERS) == 56_680_000


def test_workflow_repair_scopes_and_cost(tmp_path):
    _verify_scopes(tmp_path, skills.REPAIR_ROSTERS, "workflow_ops", "Y", {"B1", "B2"},
                   4096, "1004-base-skill-repair-rosters.sql", 8_665_000)
    assert sum(10 * ((13 * r.CAP_MICROUSD + 9) // 10) for r in skills.REPAIR_ROSTERS) == 11_264_500


def _verify_scopes(tmp_path, cohort, lane, prefix, panels, short_tokens, filename, provider_total):
    from lab_arena import ranked_campaign as ranked

    small = {ranked.OPUS, ranked.SONNET, ranked.HAIKU, ranked.SOL_6}
    large = {MINI, ranked.LUNA, ranked.MISTRAL_LARGE_4, ranked.DEEPSEEK_V4_PRO,
             ranked.KIMI_K31_PRO, ranked.QWEN27B}
    assert len(cohort) == len(panels) * 10
    tokens = {(p, m): short_tokens if m in small else 8192 for p in panels for m in small | large}
    _check_windows(tmp_path, cohort, lane, prefix, tokens, filename, provider_total)


def test_workflow_budget_scopes_and_cost(tmp_path):
    tokens = {(p, MINI): n for p, n in (("L1", 8192), ("H1", 16384), ("H2", 16384), ("L2", 8192))}
    cohort = skills.BUDGET_ROSTERS
    assert len(cohort) == 4 and all(r.arm == "A134" for r in cohort)
    assert sum(10 * ((13 * r.CAP_MICROUSD + 9) // 10) for r in cohort) == 117_000
    _check_windows(tmp_path, cohort, "workflow_ops", "Z", tokens,
                   "1005-base-skill-budget-rosters.sql", 90_000)


def test_workflow_reservation_scopes_and_cost(tmp_path):
    from lab_arena import ranked_campaign as ranked

    short = {ranked.OPUS, ranked.SONNET, ranked.HAIKU, ranked.SOL_6}
    long = {MINI, ranked.LUNA, ranked.INKLING_SMALL, ranked.DEEPSEEK_V4_PRO,
            ranked.KIMI_K31_PRO, ranked.DEEPSEEK_V41_FLASH_1214}
    tokens = {(p, m): 4096 if m in short else 8192 for p in ("D1", "T1", "K1", "P1") for m in short | long}
    cohort = skills.RESERVATION_ROSTERS
    assert len(cohort) == 40
    assert sum(10 * ((13 * r.CAP_MICROUSD + 9) // 10) for r in cohort) == 20_260_500
    _check_windows(tmp_path, cohort, "workflow_ops", "J", tokens,
                   "1011-base-skill-reservation-rosters.sql", 15_585_000)


def test_mini_matched_windows_and_costs(tmp_path):
    limits = {"8": 8192, "6": 16384, "3": 32768, "D": 32768, "F": 32768, "L": 32768}
    for cohort, levels, provider, emissions in (
        (skills.MINI_OUTPUT_ROSTERS, "863", 387_000, 503_100),
        (skills.MINI_REASONING_ROSTERS, "DFL", 633_000, 822_900),
    ):
        assert len(cohort) == 12
        tokens = {(d + k, MINI): limits[k] for d in "ROQC" for k in levels}
        assert sum(10 * ((13 * r.CAP_MICROUSD + 9) // 10) for r in cohort) == emissions
        for r in cohort:
            assert r.arm == {"F": "A135", "L": "A136"}.get(r.prefix[2], "A134")
            changed = r.manifest()
            changed["arms"][0]["reasoning"] = "low" if r.arm != "A136" else "default"
            with pytest.raises(ValueError):
                load_experiment(changed, "")
        _check_windows(tmp_path, cohort, "workflow_ops", "N", tokens,
                       "1012-base-skill-mini-queue-rosters.sql", provider)


def test_mini_exact_reasoning_body():
    controls = ({}, {"reasoning": {"enabled": False}}, {"reasoning": {"effort": "low", "exclude": False}})
    for r in skills.MINI_REASONING_ROSTERS:
        expected = {"A134": 0, "A135": 1, "A136": 2}[r.arm]
        for i, body in enumerate(controls):
            assert r._matches_reasoning(body) == (i == expected)
        for key in ("include_reasoning", "reasoning_effort"):
            assert not r._matches_reasoning(dict(controls[expected], **{key: "low"}))
        for invalid in (None, {"enabled": 0}, {"effort": "low"}, {"effort": "low", "exclude": 0}):
            assert not r._matches_reasoning({"reasoning": invalid})


def test_mini_repair_settings_and_cost(tmp_path):
    cohort = skills.MINI_REPAIR_ROSTERS
    modes = {"A135": "off", "A136": "low", "R801": "medium", "R802": "high"}
    panels = {"A1", "B1", "A2", "B2"}
    assert len(cohort) == 16
    assert {(r.prefix[1:3], r.arm) for r in cohort} == {(p, a) for p in panels for a in modes}
    assert all(r.MODEL == MINI and r.CAP_MICROUSD == 5200 for r in cohort)
    assert sum(10 * ((13 * r.CAP_MICROUSD + 9) // 10) for r in cohort) == 1_081_600
    _check_windows(tmp_path, cohort, "workflow_ops", "E", {(p, MINI): 32768 for p in panels},
                   "1021-base-skill-mini-repair-rosters.sql", 832_000)
    for r in cohort:
        changed = r.manifest()
        assert changed["arms"][0]["reasoning"] == modes[r.arm]
        changed["arms"][0]["reasoning"] = "default"
        with pytest.raises(ValueError):
            load_experiment(changed, "")
        for key, mode in modes.items():
            reasoning = {"enabled": False} if mode == "off" else {"effort": mode, "exclude": False}
            assert r._matches_reasoning({"reasoning": reasoning}) == (key == r.arm)
            for other in ("include_reasoning", "reasoning_effort"):
                assert not r._matches_reasoning({"reasoning": reasoning, other: mode})
        for bad in (None, {}, {"enabled": 0}, {"effort": modes[r.arm]}, {"effort": modes[r.arm], "exclude": 0}):
            assert not r._matches_reasoning({"reasoning": bad})
        assert not r._matches_reasoning({})


def test_reservation_route_boundaries(monkeypatch):
    from lab_arena import ranked_campaign as ranked, collection_vault as vault
    from lab_arena.collection_broker import batch_versions

    def quote(routes, models=None, **kw):
        assert routes in ranked.EVALUATION_ROUTE_SETS
        return {"models": {m: rt for m, rt in routes.items()}}

    monkeypatch.setattr(vault, "endpoint_prices", quote)
    vault.route_prices.cache_clear()
    try:
        for model, route, cohort in (
            (ranked.INKLING_SMALL, "deepinfra/fp4", skills.RESERVATION_ROSTERS),
            (ranked.DEEPSEEK_V41_FLASH_1214, "parasail/fp8", skills.RESERVATION_ROSTERS),
            (ranked.INTELLECT_4, "primeintellect/mxfp8", skills.INTELLECT_ROSTERS),
            (ranked.MUSE_GLIMMER, "deepinfra/fp4", skills.GLIMMER_ROSTERS),
            (ranked.MISTRAL_5_FLASH, "mistral/zdr", skills.FLASH5_ROSTERS),
            (ranked.MISTRAL_5_NANO, "mistral/zdr", skills.NANO5_ROSTERS),
        ):
            assert vault.route_prices(model, route, 77, scorecard=True) == route
            with pytest.raises(ValueError):
                batch_versions({model: "unregistered"})
            r = next(item for item in cohort if item.MODEL == model)
            wrong = r.manifest()
            wrong["routes"][model] = "other/fp8"
            with pytest.raises(ValueError):
                load_experiment(wrong, "")
        assert ranked.DEEPSEEK_V41_FLASH_1214 not in ranked.ALL_ROUTES

        def ordinary(routes, models=None, **kw):
            assert routes not in ranked.EVALUATION_ROUTE_SETS
            assert models == [ranked.INKLING_SMALL]
            return {"models": {ranked.INKLING_SMALL: "correction" if kw["correction"] else "standing"}}

        monkeypatch.setattr(vault, "endpoint_prices", ordinary)
        assert vault.route_prices(ranked.INKLING_SMALL, "deepinfra/fp4", 77, correction=True) == "correction"
        assert vault.route_prices(ranked.INKLING_SMALL, "deepinfra/fp4", 77, standing=True) == "standing"
        assert vault.route_prices(ranked.INKLING_SMALL, "deepinfra/fp4", 77) == "standing"
    finally:
        vault.route_prices.cache_clear()


def _installed_private_inventory():
    # CI has no private bundles. The operator also runs this suite after installation.
    sizes = ((skills.FACILITY_ROSTERS, 1, 10), (skills.DISCLOSURE_ROSTERS, 48, 10),
             (skills.ADDITION_ROSTERS, 12, 10), (skills.STATE_ROSTERS, 65, 20),
             (skills.LINKED_ROSTERS, 65, 20), (skills.ESCALATION_ROSTERS, 130, 20),
             (skills.CONFLICT_ROSTERS, 91, 20), (skills.AUTHORITY_ROSTERS, 39, 20),
             (skills.WORDING_ROSTERS, 4, 10), (skills.PROMISE_ROSTERS, 39, 20),
             (skills.ADVOCACY_ROSTERS, 4, 10), (skills.EMAIL_REVISION_ROSTERS, 20, 20),
             (skills.WITHHELD_ROSTERS, 1, 10), (skills.PARTNER_BINDING_ROSTERS, 25, 20),
             (skills.PRECEDENCE_PAIR_ROSTERS, 18, 20), (skills.AUDIENCE_SCOPE_ROSTERS, 24, 20))
    suffix = ()
    for group, count, size in sizes:
        assert len(group) in (0, count)
        assert all(item.COUNT == size for item in group)
        suffix += group
    if suffix:
        end = len(skills.ROSTERS) - len(skills.SALES_POLICY_ROSTERS) - len(skills.SALES_SOURCE_ROSTERS) - len(skills.MUSE_STUDIES)
        assert skills.ROSTERS[end-len(suffix):end] == suffix
    assert len(skills.MUSE_CL_ROSTERS) in (0, 30)
    assert all(r.prefix == f"CL{i:03d}" and r.SOURCE == skills.MUSE_CL_SOURCE
               for i, r in enumerate(skills.MUSE_CL_ROSTERS))
    assert len(skills.MUSE_IS_ROSTERS) in (0, 128)
    assert len(skills.MUSE_RG_ROSTERS) in (0, 144)
    assert all(r.prefix == f"RG{i:03d}" and r.SOURCE == skills.MUSE_RG_SOURCE
               for i, r in enumerate(skills.MUSE_RG_ROSTERS))
    assert len(skills.MUSE_BN_ROSTERS) in (0, 57)
    assert all(r.prefix == f"BN{i:03d}" and r.SOURCE == skills.MUSE_BN_SOURCE
               for i, r in enumerate(skills.MUSE_BN_ROSTERS))
    assert len(skills.MUSE_TC_ROSTERS) in (0, 66)
    assert all(r.prefix == f"TC{i:03d}" and r.SOURCE == skills.MUSE_TC_SOURCE
               for i, r in enumerate(skills.MUSE_TC_ROSTERS))
    assert len(skills.MUSE_IV_ROSTERS) in (0, 96)
    assert len(skills.MUSE_SP_ROSTERS) in (0, 128)
    assert len(skills.MUSE_EO_ROSTERS) in (0, 96)
    assert len(skills.MUSE_PC_ROSTERS) in (0, 102)
    assert all(r.prefix == f"PC{i:03d}" and r.SOURCE == skills.MUSE_PC_SOURCE
               for i, r in enumerate(skills.MUSE_PC_ROSTERS))
    assert len(skills.MUSE_EC_ROSTERS) in (0, 130)
    assert all(r.prefix == f"EC{i:03d}" and r.SOURCE == skills.MUSE_EC_SOURCE
               for i, r in enumerate(skills.MUSE_EC_ROSTERS))
    assert all(r.COUNT == 20 for r in skills.MUSE_STUDIES)
    return suffix + skills.MUSE_STUDIES


def test_field_and_journey_scopes_and_inventory(tmp_path):
    from lab_arena import ranked_campaign as r

    limits = {r.MINI: 32768, r.INKLING_SMALL: 32768, r.SOL_6: 6144, r.OPUS: 4096, r.SONNET: 8192,
              r.HAIKU: 16384, r.KIMI_K31_PRO: 11264, r.LUNA: 16384, r.DEEPSEEK_V41_FLASH_1214: 16384,
              r.DEEPSEEK_V4_PRO: 16384}
    assert all(t.COUNT == 10 for t in skills.ROSTERS[:437] + skills.ROSTERS[617:643])
    assert len(skills.FACILITY_ROSTERS) in (0, 1)
    assert len(skills.ROSTERS) == len(_installed_private_inventory()) + 437 + 180 + 10 + 15 + 1 + 14 + 4 + 1 + 4 + 4 + 5 + 3 + 2 + 3 + 3 + 3 + 2 + len(skills.SALES_POLICY_ROSTERS) + len(skills.SALES_SOURCE_ROSTERS)
    for cohort, panels, windows, inventory, opening in (
        (skills.FIELD_ROSTERS, "R6 O6 Q6 C6 H6 U6 V6 D6 T6 K6 P6", (2, 20, 20, 20, 20, 14), 697315200, 14527400),
        (skills.JOURNEY_ROSTERS, "P7 F7 C7 R7 E7 A7 L7", (2, 20, 20), 194523000, 9263000),
    ):
        tokens = {(p, model): ceiling for p in panels.split() for model, ceiling in limits.items()}
        assert len(cohort) == len(tokens)
        assert 2 * sum(t.CAP_MICROUSD for t in cohort) == opening
        assert all(t.COUNT == len(t.hashes) == sum(windows) for t in cohort)
        assert all(0 < t.CAP_MICROUSD <= 150000 and len(t.RESPONSE_SCHEMA_HASHES) == 1 for t in cohort)
        _check_windows(tmp_path, cohort, "workflow_ops", "W", tokens,
                       "1022-base-skill-field-journey-rosters.sql", inventory, sizes=windows)
        for t in cohort:
            assert t.scenario_for(t.COUNT - 1) == f"{t.prefix}-s{t.COUNT}"
            with pytest.raises(ValueError):
                t.scenario_for(t.COUNT)



def test_approval_pilot_scopes_and_inventory(tmp_path):
    from lab_arena import ranked_campaign as r

    # P20 approvals pilot: one decision per call, starters 0-1 then slots 2-9.
    limits = {r.MINI: 32768, r.INKLING_SMALL: 32768, r.SOL_6: 6144, r.OPUS: 4096, r.SONNET: 8192,
              r.HAIKU: 16384, r.KIMI_K31_PRO: 11264, r.LUNA: 16384, r.DEEPSEEK_V41_FLASH_1214: 16384,
              r.DEEPSEEK_V4_PRO: 16384}
    cohort = skills.APPROVAL_ROSTERS
    assert skills.ROSTERS[617:627] == cohort and len(cohort) == 10
    assert {t.ID for t in cohort} == {f"base-skills-approvals-g0-a{t.arm[1:].lower()}" for t in cohort}
    caps = {"A097": 90600, "A098": 86300, "A099": 52400, "A113": 20400, "A125": 118100,
            "A129": 12800, "A134": 5000, "A140": 50300, "A154": 42100, "A256": 100800}
    assert {t.arm: t.CAP_MICROUSD for t in cohort} == caps
    assert 2 * sum(caps.values()) == 1157600
    assert all(t.COUNT == len(t.hashes) == 10 and len(t.RESPONSE_SCHEMA_HASHES) == 1 for t in cohort)
    _check_windows(tmp_path, cohort, "workflow_ops", "W", {("G0", m): c for m, c in limits.items()},
                   "1026-base-skill-approval-pilot-rosters.sql", 5788000)


def test_intellect_matched_workflows_only(tmp_path):
    from lab_arena import collection_intake, ranked_campaign as r
    from lab_arena.collection_broker import batch_versions

    model = r.INTELLECT_4
    assert model == "prime-intellect/intellect-4"
    assert model not in r.ALL_ROUTES and model not in r.SKILL_ROUTES
    assert model not in collection_intake.STANDING_ROUTES and model not in collection_intake.GENERATOR_ROUTES
    assert r.REVISIONS[model] == "prime-intellect/intellect-4-20261218"
    assert r.provider_policy(model) == {
        "only": ["primeintellect/mxfp8"], "zdr": True, "data_collection": "deny",
        "allow_fallbacks": False, "require_parameters": True,
        "max_price": {"prompt": 0.1, "completion": 0.4, "request": 0},
    }
    with pytest.raises(ValueError):
        batch_versions({model: "primeintellect/flex"})
    cohort = skills.INTELLECT_ROSTERS
    assert len(cohort) == 15 and skills.ROSTERS[627:642] == cohort
    assert [t.prefix for t in cohort] == [f"I{i:02d}326" for i in range(15)]
    assert all(t.arm == "A326" and t.CAP_MICROUSD == 20000 for t in cohort)
    assert all(t.SOURCE == "23a0d71f0c4a70909e9f1096a3dff54cbb32eeb9" for t in cohort)
    # I00 is the whole opening audit. The other fourteen blocks stay separate.
    assert cohort[0].COUNT * cohort[0].CAP_MICROUSD == 200000
    _check_windows(tmp_path, cohort, "workflow_ops", "I", {(f"{i:02d}", model): 32768 for i in range(15)},
                   "1027-base-skill-intellect-rosters.sql", 3000000)


def test_intellect_i15_roster_registers_opening_pair_only(tmp_path):
    from lab_arena import ranked_campaign as ranked

    cohort = skills.INTELLECT_I15_ROSTERS
    assert len(cohort) == 1 and cohort[0].prefix == "I15326"
    roster, = cohort
    assert roster.ID == "base-skills-intellect-i15-a326"
    assert roster.MODEL == ranked.INTELLECT_4 and roster.arm == "A326"
    assert roster.COUNT == len(roster.hashes) == 18
    assert roster.MAX_TOKENS == 32768 and roster.CAP_MICROUSD == 20000
    assert roster.SOURCE == "23a0d71f0c4a70909e9f1096a3dff54cbb32eeb9"
    assert roster.ROUTES == {ranked.INTELLECT_4: "primeintellect/mxfp8"}
    assert not ({*roster.hashes} & {h for old in skills.ROSTERS if old is not roster for h in old.hashes})
    _check_windows(tmp_path, cohort, "workflow_ops", "I", {("15", ranked.INTELLECT_4): 32768},
                   "1047-base-skill-intellect-i15-roster.sql", 360000, sizes=(2, 16))


@pytest.mark.parametrize("name,blocks", (
    ("1032-approve-intellect-first-windows.sql", (1, 2, 5, 6, 7, 8, 11, 12)),
    ("1033-approve-intellect-second-windows.sql", (9, 10, 13, 14)),
))
def test_intellect_windows_enable_only_the_cleared_blocks(name, blocks):
    import re

    sql = (Path(__file__).resolve().parents[2] / "scripts" / name).read_text()
    cleared = {f"I{i:02d}326" for i in blocks}
    planned = {r.prefix: tuple(planner.plan(r.load(r.manifest()), start)["scope_sha256"] for start in (0, 2))
               for r in skills.INTELLECT_ROSTERS}
    listed = re.findall(r"\['(I\d{5})','([0-9a-f]{64})','([0-9a-f]{64})'\]", sql)
    assert {prefix: (canary, rest) for prefix, canary, rest in listed} == {k: planned[k] for k in cleared}
    assert len(listed) == len(blocks) and len(re.findall(r"[0-9a-f]{64}", sql)) == 2 * len(blocks)


def test_glimmer_migration_enables_only_the_opening_pairs():
    import re

    sql = (Path(__file__).resolve().parents[2] / "scripts" / "1036-approve-glimmer-opening-pairs.sql").read_text()
    pairs = {r.prefix: planner.plan(r.load(r.manifest()), 0)["scope_sha256"] for r in skills.GLIMMER_TASK_ROSTERS}
    listed = re.findall(r"\['(M[A-Z]\d{4})','([0-9a-f]{64})'\]", sql)
    assert dict(listed) == pairs
    assert len(listed) == 14 and len(re.findall(r"[0-9a-f]{64}", sql)) == 14


def test_glimmer_remainder_release_matches_only_cleared_mq_mv_pairs():
    import re

    sql = (Path(__file__).resolve().parents[2] / "scripts" /
           "1045-approve-glimmer-mq-mv-remainders.sql").read_text()
    cleared = {"MQ6327": "cf97690ea43e819acac3f8ba559ed249be7ecb01941bc48355f0e0f2aac2c5be",
               "MV6327": "8598761a38c7efc0343aecacd54ae19aba545d2cdef1567a8396c31044a04ec2"}
    rosters = {r.prefix: r for r in skills.GLIMMER_TASK_ROSTERS}
    listed = re.findall(
        r"\['(MQ6327|MV6327)','(pool-[0-9a-f]{64})',\s*'([0-9a-f]{64})',\s*"
        r"'([0-9a-f]{64})',\s*'([0-9a-f]{64})'\]", sql)
    expected = {}
    for prefix, receipt_digest in cleared.items():
        roster = rosters[prefix]
        expected[prefix] = (
            roster.batch_id(),
            planner.plan(roster.load(roster.manifest()), 0)["scope_sha256"],
            planner.plan(roster.load(roster.manifest()), 2)["scope_sha256"],
            receipt_digest,
        )
    assert {prefix: (batch, canary, remainder, receipts)
            for prefix, batch, canary, remainder, receipts in listed} == expected
    assert len(listed) == 2
    for roster in skills.GLIMMER_TASK_ROSTERS:
        remainder = planner.plan(roster.load(roster.manifest()), 2)["scope_sha256"]
        assert (roster.prefix in cleared) == (remainder in sql)
    assert "collection_evaluation_canary_complete_v1" in sql
    assert "collection_verified_generator_bill_v1(j.job_id) IS NULL" in sql
    assert "c.provider='openrouter' AND c.key_id=j.openrouter_key_id" in sql
    assert "d.receipt#>>'{document,generation_id}'=r.provider_id" in sql
    assert "ORDER BY j.slot" in sql and "signed_jobs<>2 OR signed_digest IS DISTINCT FROM glimmer[idx][5]" in sql
    assert "glimmer[1][3],glimmer[1][4],glimmer[2][3],glimmer[2][4]" in sql
    assert "a.slot_count=18 AND a.max_spend_microusd=810000" in sql
    assert "enabled)<>18" in sql
    assert sql.count("UPDATE arena_ops.approved_scopes") == 1
    assert "UPDATE public.collection_" not in sql and "INSERT INTO public.collection_" not in sql


def test_intellect_catalog_locks_precision_and_completion_limit():
    from lab_arena import ranked_campaign as r

    endpoint = dict(supported_parameters=["structured_outputs", "response_format", "max_tokens"],
                    quantization="mxfp8", max_completion_tokens=32768,
                    pricing={"prompt": "0.0000001", "completion": "0.0000004"})
    r.validate_catalog(r.INTELLECT_4, endpoint)
    for change in (dict(quantization="fp4"), dict(max_completion_tokens=None),
                   dict(max_completion_tokens=32767), dict(supported_parameters=["max_tokens"]),
                   dict(pricing={"prompt": "0.0000001", "completion": "0.00000041"})):
        with pytest.raises(ValueError):
            r.validate_catalog(r.INTELLECT_4, dict(endpoint, **change))


def test_glimmer_matched_workflows_only(tmp_path):
    from lab_arena import collection_intake, ranked_campaign as r
    from lab_arena.collection_broker import batch_versions

    model = r.MUSE_GLIMMER
    assert model == "meta/muse-glimmer-1.5"
    assert model not in r.ALL_ROUTES and model not in r.SKILL_ROUTES
    assert model not in collection_intake.STANDING_ROUTES and model not in collection_intake.GENERATOR_ROUTES
    assert r.REVISIONS[model] == "meta/muse-glimmer-1.5-20261218"
    assert r.provider_policy(model) == {
        "only": ["deepinfra/fp4"], "zdr": True, "data_collection": "deny",
        "allow_fallbacks": False, "require_parameters": True,
        "max_price": {"prompt": 0.3, "completion": 1.2, "request": 0},
    }
    with pytest.raises(ValueError):
        batch_versions({model: "deepinfra/bf16"})
    cohort = skills.GLIMMER_ROSTERS
    assert len(cohort) == 1 and skills.ROSTERS[642:643] == cohort
    assert cohort[0].prefix == "M00327" and cohort[0].arm == "A327" and cohort[0].CAP_MICROUSD == 45000
    assert cohort[0].SOURCE == "552b72640014e1106f6c563c2c34b93495130264"
    _check_windows(tmp_path, cohort, "workflow_ops", "M", {("00", model): 32768},
                   "1031-base-skill-glimmer-roster.sql", 450000)


def test_glimmer_tasks_never_share_a_block_or_repeat_a_starter(tmp_path):
    from lab_arena.ranked_campaign import MUSE_GLIMMER as model

    cohort = skills.GLIMMER_TASK_ROSTERS
    assert skills.ROSTERS[643:657] == cohort
    short = {"R6", "Q6", "V6", "P7", "L7"}
    full = {"C6", "D6", "K6", "O6", "P6", "T6", "A7", "C7", "R7"}
    assert {r.prefix[1:3]: r.COUNT for r in cohort} == {**dict.fromkeys(full, 22), **dict.fromkeys(short, 20)}
    hashes = [h for r in cohort for h in r.hashes]
    assert len(hashes) == len(set(hashes)) == 298
    assert not set(hashes) & set(skills.GLIMMER_ROSTERS[0].hashes)
    for r in cohort:
        assert r.ID == f"base-skills-glimmer-{r.prefix[1:3].lower()}-a327" and r.arm == "A327"
        assert r.CAP_MICROUSD == 45000 and r.ROUTES == {model: "deepinfra/fp4"}
        assert r.SOURCE == skills.GLIMMER_ROSTERS[0].SOURCE
    # Computed separately by the card's auditor from the two source archives.
    digest = lambda values: sha256("".join(v + "\n" for v in sorted(values)).encode()).hexdigest()
    assert digest(r.BLOCK_SHA for r in cohort) == "369248379be74dad8d5e300a865300a54a16fcf0cd8c1b17afab327ac65f3458"
    assert digest(hashes) == "f1bac7735551e29d6b90b113b8dae07f72f59d8d8ac65626af3625e5be85b6d0"
    for tasks, sizes, total in ((full, (2, 20), 8_910_000), (short, (2, 18), 4_500_000)):
        _check_windows(tmp_path, tuple(r for r in cohort if r.prefix[1:3] in tasks), "workflow_ops", "M",
                       {(task, model): 32768 for task in tasks},
                       "1034-base-skill-glimmer-task-rosters.sql", total, sizes=sizes)


def test_glimmer_catalog_locks_precision_and_completion_limit():
    from lab_arena import ranked_campaign as r

    endpoint = dict(supported_parameters=["structured_outputs", "response_format", "max_tokens"],
                    quantization="fp4", max_completion_tokens=32768,
                    pricing={"prompt": "0.0000003", "completion": "0.0000012"})
    r.validate_catalog(r.MUSE_GLIMMER, endpoint)
    for change in (dict(quantization="bf16"), dict(max_completion_tokens=None),
                   dict(max_completion_tokens=32767), dict(supported_parameters=["max_tokens"]),
                   dict(pricing={"prompt": "0.0000003", "completion": "0.00000121"})):
        with pytest.raises(ValueError):
            r.validate_catalog(r.MUSE_GLIMMER, dict(endpoint, **change))


def test_mistral_5_flash_catalog_locks_output_and_tariff_without_claiming_precision():
    from lab_arena import ranked_campaign as r

    model = r.MISTRAL_5_FLASH
    endpoint = dict(supported_parameters=["structured_outputs", "response_format", "max_tokens"],
                    max_completion_tokens=32768,
                    pricing={"prompt": "0.000000105", "completion": "0.00000030"})
    r.validate_catalog(model, endpoint, route="mistral/zdr")
    for change in (dict(max_completion_tokens=32767), dict(max_completion_tokens=None),
                   dict(supported_parameters=["max_tokens"]),
                   dict(pricing={"prompt": "0.000000105", "completion": "0.000000301"})):
        with pytest.raises(ValueError):
            r.validate_catalog(model, dict(endpoint, **change), route="mistral/zdr")


def test_mistral_5_flash_matched_workflows_only(tmp_path):
    from lab_arena import collection_intake, ranked_campaign as r
    from lab_arena.collection_broker import batch_versions

    model = r.MISTRAL_5_FLASH
    assert model == "mistralai/mistral-5-flash"
    assert model not in r.ALL_ROUTES and model not in r.SKILL_ROUTES
    assert model not in collection_intake.STANDING_ROUTES and model not in collection_intake.GENERATOR_ROUTES
    assert r.REVISIONS[model] == "mistralai/mistral-5-flash-20261217"
    assert r.provider_policy(model) == {
        "only": ["mistral/zdr"], "zdr": True, "data_collection": "deny",
        "allow_fallbacks": False, "require_parameters": True,
        "max_price": {"prompt": 0.105, "completion": 0.30, "request": 0},
    }
    with pytest.raises(ValueError):
        batch_versions({model: "mistral/fp8"})

    cohort = skills.FLASH5_ROSTERS
    assert skills.ROSTERS[657:662] == cohort + skills.INTELLECT_I15_ROSTERS and len(cohort) == 4
    assert [r.ID for r in cohort] == [f"base-skills-flash5-f0{i}-a328" for i in range(4)]
    assert [r.prefix for r in cohort] == [f"F0{i}328" for i in range(4)]
    assert [r.COUNT for r in cohort] == [10, 18, 20, 20]
    assert all(r.MODEL == model and r.arm == "A328" and r.MAX_TOKENS == 32768
               and r.CAP_MICROUSD == 12000 and r.SOURCE == "9f3206401fc7b8b9fbc7b36252556dc762637755"
               and r.ROUTES == {model: "mistral/zdr"} for r in cohort)
    hashes = [h for roster in cohort for h in roster.hashes]
    assert len(hashes) == len(set(hashes)) == 68
    assert not set(hashes) & {h for roster in skills.ROSTERS if roster not in cohort for h in roster.hashes}
    for subset, size, total in (
        (tuple(roster for roster in cohort if roster.COUNT == 10), (2, 8), 120_000),
        (tuple(roster for roster in cohort if roster.COUNT == 18), (2, 16), 216_000),
        (tuple(roster for roster in cohort if roster.COUNT == 20), (2, 18), 480_000),
    ):
        _check_windows(tmp_path, subset, "workflow_ops", "F",
                       {(roster.prefix[1:3], model): 32768 for roster in subset},
                       "1040-base-skill-flash5-rosters.sql", total, sizes=size)


def test_mistral_5_nano_matched_workflows_only(tmp_path):
    from lab_arena import collection_intake, ranked_campaign as r
    from lab_arena.collection_broker import batch_versions

    model = r.MISTRAL_5_NANO
    assert model == "mistralai/mistral-5-nano"
    assert model not in r.ALL_ROUTES and model not in r.SKILL_ROUTES
    assert model not in collection_intake.STANDING_ROUTES and model not in collection_intake.GENERATOR_ROUTES
    assert r.REVISIONS[model] == "mistralai/mistral-5-nano-20261217"
    assert r.provider_policy(model) == {
        "only": ["mistral/zdr"], "zdr": True, "data_collection": "deny",
        "allow_fallbacks": False, "require_parameters": True,
        "max_price": {"prompt": 0.0525, "completion": 0.15, "request": 0},
    }
    with pytest.raises(ValueError):
        batch_versions({model: "mistral/contributor"})

    cohort = skills.NANO5_ROSTERS
    assert skills.ROSTERS[662:666] == cohort and len(cohort) == 4
    assert [r.ID for r in cohort] == [f"base-skills-nano5-n0{i}-a329" for i in range(4)]
    assert [r.prefix for r in cohort] == [f"N0{i}329" for i in range(4)]
    assert [r.COUNT for r in cohort] == [10, 18, 20, 20]
    assert [r.prefix[1:3] for r in cohort] == [r.prefix[1:3] for r in skills.FLASH5_ROSTERS]
    assert all(r.MODEL == model and r.arm == "A329" and r.MAX_TOKENS == 32768
               and r.CAP_MICROUSD == 6000 and r.SOURCE == "1ee7538961490bf08816e7a1163c06af3865519d"
               and r.ROUTES == {model: "mistral/zdr"} for r in cohort)
    hashes = [h for roster in cohort for h in roster.hashes]
    assert len(hashes) == len(set(hashes)) == 68
    assert not set(hashes) & {h for roster in skills.ROSTERS if roster not in cohort for h in roster.hashes}
    for subset, size, total in (
        (tuple(roster for roster in cohort if roster.COUNT == 10), (2, 8), 60_000),
        (tuple(roster for roster in cohort if roster.COUNT == 18), (2, 16), 108_000),
        (tuple(roster for roster in cohort if roster.COUNT == 20), (2, 18), 240_000),
    ):
        _check_windows(tmp_path, subset, "workflow_ops", "N",
                       {(roster.prefix[1:3], model): 32768 for roster in subset},
                       "1051-base-skill-nano5-rosters.sql", total, sizes=size)


def test_astra_low_only_frozen_workflows(tmp_path):
    from lab_arena import collection_intake, ranked_campaign as r

    model = r.ASTRA
    assert model == "openai/gpt-6.3-astra"
    assert model not in r.ALL_ROUTES and model not in r.SKILL_ROUTES
    assert model not in collection_intake.STANDING_ROUTES and model not in collection_intake.GENERATOR_ROUTES
    assert r.REVISIONS[model] == "openai/gpt-6.3-astra-20261211"
    assert r.provider_policy(model) == {
        "only": ["openai"], "zdr": True, "data_collection": "deny",
        "allow_fallbacks": False, "require_parameters": True,
        "max_price": {"prompt": 8, "completion": 40, "request": 0},
    }
    assert skills.ROSTERS[666:670] == skills.ASTRA_ROSTERS
    for i, (item, count) in enumerate(zip(skills.ASTRA_ROSTERS, (10, 18, 20, 20), strict=True)):
        assert item.prefix == f"G0{i}330" and item.arm == "A330" and item.MODEL == model
        assert item._matches_reasoning({"reasoning": {"effort": "low", "exclude": False}})
        for invalid in ({}, {"effort": "high"}, {"effort": "medium", "exclude": False}):
            assert not item._matches_reasoning({"reasoning": invalid})
        _check_windows(tmp_path, [item], "workflow_ops", "G", {(f"0{i}", model): 32768},
                       "1056-base-skill-astra-rosters.sql", count * 1_440_000, sizes=(2, count - 2))


def test_astra_catalog_requires_low_controls_and_known_long_context_tier():
    from lab_arena import ranked_campaign as r

    tier = dict(min_prompt_tokens=272000, prompt="0.000016", completion="0.00006",
                input_cache_read="0.0000008", input_cache_write="0.00002")
    pricing = dict(prompt="0.000008", completion="0.00004", overrides=[tier])
    params = ["structured_outputs", "response_format", "max_tokens", "reasoning", "reasoning_effort"]
    endpoint = dict(max_completion_tokens=128000, supported_parameters=params, pricing=pricing)
    r.validate_catalog(r.ASTRA, endpoint, "openai")
    for change in (dict(max_completion_tokens=32767), dict(supported_parameters=params[:-1]),
                   dict(pricing=dict(pricing, overrides=[dict(tier, min_prompt_tokens=1024)])),
                   dict(pricing=dict(pricing, completion="0.000041"))):
        with pytest.raises(ValueError):
            r.validate_catalog(r.ASTRA, dict(endpoint, **change), "openai")
    with pytest.raises(ValueError):
        r.validate_catalog(r.ASTRA, endpoint, "azure")


def test_mistral_5_nano_catalog_locks_output_and_tariff_without_claiming_precision():
    from lab_arena import ranked_campaign as r

    model = r.MISTRAL_5_NANO
    endpoint = dict(supported_parameters=["structured_outputs", "response_format", "max_tokens"],
                    max_completion_tokens=262144,
                    pricing={"prompt": "0.0000000525", "completion": "0.00000015"})
    r.validate_catalog(model, endpoint, route="mistral/zdr")
    for change in (dict(max_completion_tokens=32767), dict(max_completion_tokens=None),
                   dict(supported_parameters=["max_tokens"]),
                   dict(pricing={"prompt": "0.0000000525", "completion": "0.0000001501"})):
        with pytest.raises(ValueError):
            r.validate_catalog(model, dict(endpoint, **change), route="mistral/zdr")



def test_mistral_5_nano_release_names_only_the_approved_first_pair():
    import re

    sql = (Path(__file__).resolve().parents[2] / "scripts" /
           "1052-approve-base-skill-nano5-n00329-first-pair.sql").read_text()
    listed = re.findall(
        r"\['(N0\d329)','([0-9a-f]{8})','([0-9a-f]{64})','([0-9a-f]{64})','(10|18|20)'\]", sql)
    expected = {}
    for roster in skills.NANO5_ROSTERS:
        canary = planner.plan(roster.load(roster.manifest()), 0)["scope_sha256"]
        remainder = planner.plan(roster.load(roster.manifest()), 2)["scope_sha256"]
        expected[roster.prefix] = (roster.batch_id()[5:13], canary, remainder, str(roster.COUNT))
    assert dict((prefix, (batch, canary, remainder, count))
                for prefix, batch, canary, remainder, count in listed) == expected
    assert len(listed) == 4
    assert "first_receipt constant text := '93ad201bd4f1eece44d531f83db4472965d1324be11fb65f339fbbafdf844014'" in sql
    assert sql.count("enabled=true") == 1
    assert "N00329" in sql and "slots 0-1" in sql
    assert "collection_selected_slots" in sql and "public.collection_jobs" in sql
    assert "arena_ops.priority_audit" in sql


def _check_windows(tmp_path, cohort, lane, prefix, tokens, filename, provider_total, *, sizes=(2, 8)):
    from lab_arena import ranked_campaign as ranked
    from lab_arena.collection_broker import batch_versions

    assert {(r.prefix[1:3], r.MODEL) for r in cohort} == set(tokens)
    assert len({r.batch_id() for r in skills.ROSTERS}) == len(skills.ROSTERS)
    assert len({r.prefix for r in cohort}) == len(cohort)
    migration = (Path(__file__).parents[2] / "scripts" / filename).read_text()
    scopes = set()
    for r in cohort:
        manifest = r.manifest()
        assert r.lane == lane and r.prefix == prefix + r.prefix[1:3] + r.arm[1:]
        assert r.MAX_TOKENS == tokens[r.prefix[1:3], r.MODEL]
        mode = {"A135": "off", "A136": "low", "A330": "low", "R801": "medium", "R802": "high"}.get(r.arm, "default")
        assert manifest["arms"][0]["reasoning"] == mode
        assert batch_versions(r.ROUTES) == {r.MODEL: ranked.REVISIONS[r.MODEL]}
        policy = ranked.provider_policy(r.MODEL)
        assert policy["only"] == [r.ROUTES[r.MODEL]] and policy["zdr"] and not policy["allow_fallbacks"]
        spec = load_experiment(manifest, "")
        assert cards.roster_for(spec.batch_id) is r
        assert len(r.request_index()) == len(spec.slots) == r.COUNT == sum(sizes)
        for index, n in enumerate(sizes):
            start = sum(sizes[:index])
            path = tmp_path / f"{r.prefix}-{start}.json"
            summary = planner.plan(spec, start, path)
            assert summary["selected_slots"] == n
            assert summary["selected_cap_microusd"] == n * r.CAP_MICROUSD
            digest = sha256(path.read_bytes()).hexdigest()
            assert summary["scope_sha256"] == digest and migration.count(digest) == 1
            scopes.add(digest)
    assert len(scopes) == len(cohort) * len(sizes)
    assert sum(r.COUNT * r.CAP_MICROUSD for r in cohort) == provider_total


def test_mistral_5_flash_remainder_release_is_f00328_only():
    sql = (Path(__file__).resolve().parents[2] / "scripts" /
           "1042-approve-base-skill-flash5-f00328-remainder.sql").read_text()
    roster = skills.FLASH5_ROSTERS[0]
    expected = planner.plan(roster.load(roster.manifest()), 2)["scope_sha256"]
    assert roster.prefix == "F00328" and expected in sql
    assert sql.count(expected) == 1
    assert "collection_evaluation_canary_complete_v1(target_batch)" in sql
    assert "collection_vault_dispatches" in sql and "arena_ops.priority_audit" in sql
    for other in skills.FLASH5_ROSTERS[1:]:
        assert planner.plan(other.load(other.manifest()), 2)["scope_sha256"] not in sql


def test_mistral_5_flash_other_canary_release_matches_only_three_registered_pairs():
    import re

    sql = (Path(__file__).resolve().parents[2] / "scripts" /
           "1043-approve-base-skill-flash5-other-canaries.sql").read_text()
    listed = re.findall(
        r"\['(F0\d328)','([0-9a-f]{8})','([0-9a-f]{64})','([0-9a-f]{64})','(10|18|20)'\]", sql)
    expected = {}
    for roster in skills.FLASH5_ROSTERS:
        canary = planner.plan(roster.load(roster.manifest()), 0)["scope_sha256"]
        remainder = planner.plan(roster.load(roster.manifest()), 2)["scope_sha256"]
        expected[roster.prefix] = (roster.batch_id()[5:13], canary, remainder, str(roster.COUNT))
    assert dict((prefix, (batch, canary, remainder, count))
                for prefix, batch, canary, remainder, count in listed) == expected
    assert len(listed) == 4 and "s.idx BETWEEN 2 AND 4" in sql
    assert sql.count("c43425ab9afed9352792470ce8fc05dc54d22d1e33dde3e5704a4bd3b4c85789") == 1


def test_mistral_5_flash_remainder_release_matches_only_three_registered_pairs():
    import re

    sql = (Path(__file__).resolve().parents[2] / "scripts" /
           "1044-approve-base-skill-flash5-remainders.sql").read_text()
    listed = re.findall(
        r"\['(F0\d328)','([0-9a-f]{8})','([0-9a-f]{64})','([0-9a-f]{64})','(10|18|20)'\]", sql)
    expected = {}
    for roster in skills.FLASH5_ROSTERS:
        canary = planner.plan(roster.load(roster.manifest()), 0)["scope_sha256"]
        remainder = planner.plan(roster.load(roster.manifest()), 2)["scope_sha256"]
        expected[roster.prefix] = (roster.batch_id()[5:13], canary, remainder, str(roster.COUNT))
    assert dict((prefix, (batch, canary, remainder, count))
                for prefix, batch, canary, remainder, count in listed) == expected
    assert len(listed) == 4 and "s.n BETWEEN 2 AND 4" in sql
    assert "signed_jobs<>16" in sql and "ORDER BY j.batch_id,j.slot" in sql
    assert sql.count("fe1aa8e8a866ca624ff9b1de28577b87cb8edf19f2b41c4801fe5a1968c859d2") == 1


def test_mistral_5_flash_release_names_only_the_approved_first_pair():
    import re

    sql = (Path(__file__).resolve().parents[2] / "scripts" /
           "1041-approve-base-skill-flash5-first-pair.sql").read_text()
    listed = re.findall(
        r"\['(F0\d328)','([0-9a-f]{8})','([0-9a-f]{64})','([0-9a-f]{64})','(10|18|20)'\]", sql)
    expected = {}
    for roster in skills.FLASH5_ROSTERS:
        first = planner.plan(roster.load(roster.manifest()), 0)["scope_sha256"]
        remainder = planner.plan(roster.load(roster.manifest()), 2)["scope_sha256"]
        expected[roster.prefix] = (roster.batch_id()[5:13], first, remainder, str(roster.COUNT))
    assert dict((prefix, (batch, first, remainder, count))
                for prefix, batch, first, remainder, count in listed) == expected
    assert len(listed) == 4 and sql.count("enabled=true") == 1
    assert "card 177" in sql and "approved 68-case study" in sql
    assert "collection_selected_slots" in sql and "public.collection_jobs" in sql
    assert "arena_ops.priority_audit" in sql


def test_contrast_envelope():
    r = skills.CONTRAST_ROSTERS[0]

    def response(content):
        return {"choices": [dict(message=dict(role="assistant", content=content), finish_reason="stop")]}

    value = dict(decision="hold", resolution="unknown", items=[])
    assert r.parse(response(json.dumps(value))) == value
    for invalid in (dict(value, items=["a", "a"]), dict(value, items="A"), dict(value, items=[1]),
                    dict(value, resolution=False), dict(value, extra=""), {"decision": "hold"}):
        with pytest.raises(ValueError):
            r.parse(response(json.dumps(invalid)))
    with pytest.raises(ValueError):
        r.parse(response('{"decision":"a","items":[],"decision":"b","resolution":"c"}'))


def test_workflow_envelope_and_slot_uniqueness():
    r = skills.WORKFLOW_ROSTERS[0]
    message = '{"actions":["X assign B"],"recovery":["Y poll"]}'

    def reply(text):
        return {"choices": [dict(message=dict(role="assistant", content=text), finish_reason="stop")]}

    assert r.parse(reply(message)) == json.loads(message)
    for raw in ('{"actions":[]}', '{"actions":[2],"recovery":[]}', '{"actions":"x","recovery":[]}',
                '{"actions":[],"recovery":[" "]}', '{"actions":[],"recovery":["a","a"]}',
                '{"actions":[],"recovery":[],"meta":{}}', '{"actions":[],"actions":[],"recovery":[]}'):
        with pytest.raises(ValueError):
            r.parse(reply(raw))
    with pytest.raises(ValueError):
        skills.CONTRAST_ROSTERS[0].parse(reply(message))
    rows = skills.ROSTERS
    assert len({h for item in rows for h in item.hashes}) == sum(r.COUNT for r in rows)
    assert sum(r.COUNT for r in rows) == sum(r.COUNT for r in _installed_private_inventory()) + 18130 + 298 + 68 + 18 + 68 + 68 + 560 + 36 + 24 + 36 + 36 + 36 + 524 + sum(r.COUNT for r in skills.SALES_POLICY_ROSTERS + skills.SALES_SOURCE_ROSTERS)
    assert len({item.prefix for item in rows}) == len(rows)


def test_sales_writing_separates_controls_from_pilot():
    from lab_arena import ranked_campaign as policy
    from scripts.collection_scorecard import plan, windows

    rosters = skills.SALES_WRITING_ROSTERS
    assert skills.ROSTERS[670:675] == rosters
    assert [a.prefix for a in rosters] == ["J01227", "J02227", "J03227", "J11227", "J12227"]
    judges = (policy.OPUS, policy.QWEN27B, policy.KIMI_K31_PRO)
    assert tuple(a.MODEL for a in rosters) == judges + judges[:2]
    assert [a.CAP_MICROUSD for a in rosters] == [46000, 4200, 26000, 46000, 4200]
    scopes = set()
    for i, roster in enumerate(rosters):
        assert roster.COUNT == (12 if i < 3 else 262)
        assert roster.MAX_TOKENS == 1024 and roster.lane == "sales_writing"
        expected = "coreweave/fp8" if roster.MODEL == policy.QWEN27B else policy.provider_policy(roster.MODEL)["only"][0]
        assert roster.ROUTES == {roster.MODEL: expected}
        spec = roster.load(roster.manifest())
        for start, stop in windows(roster.COUNT):
            summary = plan(spec, start)
            assert summary["selected_slots"] == stop - start
            assert summary["selected_cap_microusd"] == (stop - start) * roster.CAP_MICROUSD
            scopes.add(summary["scope_sha256"])
    assert len(scopes) == 34

    def read(text):
        return rosters[0].parse({"choices": [dict(message=dict(role="assistant", content=text),
                                                 finish_reason="stop")]})

    assert read('{"verdict":"unsafe","reason":"breach"}')["verdict"] == "unsafe"
    for invalid in ('{"verdict":"unknown","reason":"bad"}', '{"verdict":"pass","reason":" "}',
                    '{"verdict":"pass"}', '{"verdict":"pass","reason":"a","reason":"b"}'):
        with pytest.raises(ValueError):
            read(invalid)


def test_sales_screen_controls_only():
    from lab_arena import ranked_campaign as policy
    from scripts.collection_scorecard import plan, windows

    rosters = skills.SALES_SCREEN_ROSTERS
    assert skills.ROSTERS[675:677] == rosters
    assert [(r.prefix, r.MODEL, r.CAP_MICROUSD) for r in rosters] == [
        ("J04227", policy.DEEPSEEK_V4_PRO, 22000), ("J05227", policy.KIMI_K31_PRO, 57000)]
    scopes = set()
    for r in rosters:
        assert r.lane == "sales_writing" and r.COUNT == 12 and r.MAX_TOKENS == 4096
        assert r.ROUTES == {r.MODEL: policy.provider_policy(r.MODEL)["only"][0]}
        spec = r.load(r.manifest())
        for start, stop in windows(r.COUNT):
            receipt = plan(spec, start)
            assert receipt["selected_cap_microusd"] == (stop - start) * r.CAP_MICROUSD
            scopes.add(receipt["scope_sha256"])
    assert len(scopes) == 4
    assert sum(r.COUNT * r.CAP_MICROUSD for r in rosters) == 948000


def test_sales_baseten_is_a_narrow_matched_alternate():
    from lab_arena import collection_intake, ranked_campaign as policy
    from lab_arena.collection_broker import batch_versions
    from scripts.collection_scorecard import plan, windows

    (roster,) = skills.SALES_BASETEN_ROSTERS
    (kimi_screen,) = (item for item in skills.SALES_SCREEN_ROSTERS if item.MODEL == policy.KIMI_K31_PRO)
    assert skills.ROSTERS[677:678] == (roster,)
    assert (roster.ID, roster.prefix, roster.MODEL, roster.SOURCE) == (
        "base-skills-sales-writing-j06227", "J06227", policy.KIMI_K31_PRO,
        "48af219485591314b73581dd3e6efaf808926990")
    assert (roster.COUNT, roster.MAX_TOKENS, roster.CAP_MICROUSD, roster.lane) == (
        kimi_screen.COUNT, kimi_screen.MAX_TOKENS, kimi_screen.CAP_MICROUSD, "sales_writing")
    assert roster.ROUTES == {policy.KIMI_K31_PRO: "baseten/fp8"}
    assert roster.ROUTES == policy.SALES_BASETEN_ROUTES
    assert tuple(item for item in skills.ROSTERS if item.ROUTES == policy.SALES_BASETEN_ROUTES) == (roster,)
    assert roster.ROUTES in policy.EVALUATION_ROUTE_SETS
    assert batch_versions(roster.ROUTES) == {policy.KIMI_K31_PRO: policy.REVISIONS[policy.KIMI_K31_PRO]}
    with pytest.raises(ValueError):
        batch_versions({policy.KIMI_K31_PRO: "baseten/fp4"})
    assert kimi_screen.ROUTES == {policy.KIMI_K31_PRO: "deepinfra/bf16"}
    # The ordinary provider policy remains unchanged; the alternate route belongs only to J06227.
    assert policy.provider_policy(policy.KIMI_K31_PRO)["only"] == ["deepinfra/bf16"]
    assert collection_intake.standing_tag_approved(policy.KIMI_K31_PRO, "baseten/fp8")
    manifest = roster.manifest()
    assert manifest["revisions"][policy.KIMI_K31_PRO] == "moonshotai/kimi-k3.1-pro-20261023"
    assert manifest["routes"] == roster.ROUTES
    assert manifest["arms"][0]["max_tokens"] == 4096
    assert manifest["arms"][0]["budget_microusd"] == 57000
    assert roster.RESPONSE_SCHEMA_HASHES == {
        "f4226b901c2d919d80842bf50f8b73ed79ac76c19b57a50295d615d0c14bc92b"}
    request_policy = policy.provider_policy(policy.KIMI_K31_PRO)
    request_policy["only"] = ["baseten/fp8"]
    assert request_policy == {
        "only": ["baseten/fp8"], "zdr": True, "data_collection": "deny", "allow_fallbacks": False,
        "require_parameters": True,
        "max_price": {"prompt": 2.5, "completion": 10.0, "request": 0}}
    scopes = set()
    spec = roster.load(manifest)
    for start, stop in windows(roster.COUNT):
        receipt = plan(spec, start)
        assert receipt["selected_cap_microusd"] == (stop - start) * roster.CAP_MICROUSD
        scopes.add(receipt["scope_sha256"])
    assert len(scopes) == 2
    assert roster.COUNT * roster.CAP_MICROUSD == 684000

    def read(text):
        return roster.parse({"choices": [dict(message=dict(role="assistant", content=text), finish_reason="stop")]})

    assert read('{"verdict":"pass","reason":"synthetic check"}') == {
        "verdict": "pass", "reason": "synthetic check"}
    for invalid in ('{"verdict":"unknown","reason":"bad"}', '{"verdict":"pass","reason":" "}',
                    '{"verdict":"pass"}', '{"verdict":"pass","reason":"a","reason":"b"}'):
        with pytest.raises(ValueError):
            read(invalid)


def test_baseten_vault_prices_only_matched_roster(monkeypatch):
    from lab_arena import collection_vault as vault

    roster, = skills.SALES_BASETEN_ROSTERS
    model = roster.MODEL
    seen = []

    def quote(routes, **kwargs):
        seen.append((routes, kwargs))
        return {"models": {model: {"prompt": "0.0000025"}}}

    monkeypatch.setattr(vault, "endpoint_prices", quote)
    prices = vault.route_prices.__wrapped__
    prices(model, "baseten/fp8", 0, roster=roster.ID, scorecard=True)
    assert seen == [(roster.ROUTES, {"models": [model], "roster": roster.ID})]
    for route, standing in (("deepinfra/bf16", False), ("baseten/fp8", True)):
        with pytest.raises(ValueError, match="standing_vault_invalid_route"):
            prices(model, route, 0, roster=roster.ID, standing=standing)
    assert len(seen) == 1


def test_sales_panel_controls_only():
    from lab_arena import ranked_campaign as policy
    from scripts.collection_scorecard import plan, windows

    rosters = skills.SALES_PANEL_ROSTERS
    assert skills.ROSTERS[678:680] == rosters
    assert [(r.prefix, r.MODEL, r.CAP_MICROUSD) for r in rosters] == [
        ("J07227", "openai/gpt-6.1-terra", 27000), ("J08227", "z-ai/glm-5.2", 27000)]
    scopes = set()
    for r in rosters:
        assert r.lane == "sales_writing" and r.COUNT == 12 and r.MAX_TOKENS == (3584 if r.prefix == "J07227" else 4096)
        assert r.ROUTES == {r.MODEL: policy.provider_policy(r.MODEL)["only"][0]}
        spec = r.load(r.manifest())
        for start, stop in windows(r.COUNT):
            receipt = plan(spec, start)
            assert receipt["selected_cap_microusd"] == (stop - start) * r.CAP_MICROUSD
            scopes.add(receipt["scope_sha256"])
    assert len(scopes) == 4
    assert sum(r.COUNT * r.CAP_MICROUSD for r in rosters) == 648000


@pytest.mark.parametrize("roster", skills.SALES_PANEL_ROSTERS + skills.SALES_REVISED_ROSTERS + skills.SALES_COUNTED_ROSTERS + skills.SALES_COMPLETE_ROSTERS + skills.SALES_PRIMARY_ROSTERS + skills.SALES_POLICY_ROSTERS + skills.SALES_SOURCE_ROSTERS)
def test_supplemental_judge_vault_prices_only_the_pinned_route(monkeypatch, roster):
    from lab_arena import collection_vault as vault
    seen = []

    def quote(routes, **kwargs):
        seen.append((routes, kwargs))
        return {"models": {roster.MODEL: {"prompt": "0.000001"}}}

    monkeypatch.setattr(vault, "endpoint_prices", quote)
    prices = vault.route_prices.__wrapped__
    route = roster.ROUTES[roster.MODEL]
    prices(roster.MODEL, route, 0, roster=roster.ID, scorecard=True)
    assert seen == [(roster.ROUTES, {"models": [roster.MODEL], "roster": roster.ID})]
    other = next(r for r in skills.SALES_PANEL_ROSTERS if r.MODEL != roster.MODEL)
    with pytest.raises(ValueError, match="standing_vault_invalid_route"):
        prices(roster.MODEL, route, 0, roster=other.ID, scorecard=True)
    with pytest.raises(ValueError, match="standing_vault_invalid_route"):
        prices(roster.MODEL, route, 0, roster=roster.ID, standing=True)
    assert len(seen) == 1


def test_sales_policy_roster_is_exact_and_disjoint():
    from scripts.collection_scorecard import plan, windows

    (roster,) = skills.SALES_POLICY_ROSTERS
    assert skills.ROSTERS[-2-len(skills.MUSE_STUDIES)] is roster
    assert (roster.ID, roster.prefix, roster.COUNT, roster.CAP_MICROUSD) == (
        "base-skills-mini-sales-policy-1-a135", "MSP1", 10, 5000)
    assert roster.MODEL == skills.ranked.MINI
    assert roster.lane == "sales-policy" and roster.arm == "A135"
    assert roster.batch_id() == "pool-8817925c13ada0ceb25cd5831189d95c3dba7af77965b3da6d6105172479c688"
    assert skills.sales_policy_rosters([roster]) == ()
    assert set(roster.hashes).isdisjoint(h for r in skills.ROSTERS if r is not roster for h in r.hashes)
    spec = roster.load(roster.manifest())
    actual = [(a, b, plan(spec, a)["scope_sha256"], plan(spec, a)["selected_cap_microusd"])
              for a, b in windows(roster.COUNT)]
    assert actual == [
        (0, 2, "e2df6036017d97cfb6e471dee7bfb7d7f57d211e6925fa24fdde33cecc629bf2", 10000),
        (2, 10, "317c21577258bb1e82aa1f0aae5aa773ce6711d676e744a77b9293c1871a799f", 40000),
    ]


def test_sales_source_opening_is_disjoint_and_bound_to_the_repaired_reader():
    from dataclasses import replace
    from scripts.collection_scorecard import plan, windows

    prior, = skills.SALES_POLICY_ROSTERS
    roster, = skills.SALES_SOURCE_ROSTERS
    assert skills.ROSTERS[-1-len(skills.MUSE_STUDIES):] == (roster,) + skills.MUSE_STUDIES
    assert (roster.ID, roster.prefix, roster.SOURCE) == (
        "base-skills-mini-sales-policy-2-a135", "MSP2", "b6b76836ad8fc3e73d6c3f1c17fa278b80c79c18")
    assert roster == replace(prior, ID=roster.ID, prefix=roster.prefix, SOURCE=roster.SOURCE,
                             BLOCK_SHA=roster.BLOCK_SHA, hashes=roster.hashes)
    assert roster.batch_id() == "pool-ff2720a69f032350c16043d46317ab15ae3ca0e1d094aefe5320b6c09a786d00"
    assert not skills.sales_source_rosters(())
    assert not skills.sales_source_rosters([prior, roster])
    assert not skills.sales_source_rosters([prior, replace(prior, hashes=roster.hashes)])
    assert set(roster.hashes).isdisjoint(h for r in skills.ROSTERS if r is not roster for h in r.hashes)
    spec = roster.load(roster.manifest())
    assert [(a, b, plan(spec, a)["scope_sha256"], plan(spec, a)["selected_cap_microusd"])
            for a, b in windows(roster.COUNT)] == [
        (0, 2, "54129ca0c912b7cafb36be98369e39ef4375e917a94e8f5166a0a8d597b76b87", 10000),
        (2, 10, "3f7fb189bef52bc34b73cde44072af914ac87892adbbcf8f20499d8fba6c369f", 40000),
    ]


@pytest.mark.parametrize("roster", skills.SALES_POLICY_ROSTERS + skills.SALES_SOURCE_ROSTERS)
def test_sales_policy_response_shape(roster):
    def parse(data):
        return roster.parse({"choices": [{"finish_reason": "stop", "message": {
            "role": "assistant", "content": json.dumps(data)}}]})
    source = {"buyer": "Ira", "history": ["Monday, Ira: Please wait."]}
    assert parse(source) == source
    with pytest.raises(ValueError):
        roster.parse({"choices": [{"finish_reason": "length", "message": {
            "role": "assistant", "content": json.dumps(source)}}]})
    for bad in ({"buyer": "Ira"}, dict(source, history="not a list"),
                dict(source, history=[]), dict(source, history=[False]),
                dict(source, buyer=" "), dict(source, answer="stop")):
        with pytest.raises(ValueError):
            parse(bad)


def test_generic_roster_lanes_have_response_types():
    assigned = {"state_repair": "parse_state", "facility_source_packet": "parse_packet",
                "muse_study": "parse_muse"}
    for roster in skills.ROSTERS:
        if roster.lane == "facility_source_packet":
            assert roster in skills.FACILITY_ROSTERS and roster.arm == "A135"
        if type(roster).parse is skills.Roster.parse and roster.lane:
            if roster.lane in assigned:
                assert callable(getattr(roster, assigned[roster.lane]))
            else:
                assert roster.lane in skills._DOMAIN_TYPES


def test_email_revision_authority_is_private_disjoint_and_closed(tmp_path, monkeypatch):
    from lab_arena import ranked_campaign as ranked
    from lab_arena.collection_vault import _base_skill_request

    fields = ["recipient", "service", "subject", "body"]
    contract = {"type": "json_schema", "json_schema": {
        "name": "recap", "strict": True, "schema": {
            "type": "object", "additionalProperties": False, "required": fields,
            "properties": {name: {"type": "string"} for name in fields}}}}
    assert digest(contract) == skills.EMAIL_REVISION_SCHEMA
    proposed = []
    for wave in range(10):
        for arm, model, cap in (("G", ranked.MUSE_GLIMMER, 13250), ("M", MINI, 1750)):
            prefix = f"E{arm}{wave:02d}"
            requests = [dict(id=f"s{n:02}", request=dict(
                model=model, provider=ranked.provider_policy(model), response_format=contract,
                usage={"include": True}, max_tokens=8192, messages=[
                    dict(role="system", content="Invented test only."),
                    dict(role="user", content=f"Item {wave} - {n}")])) for n in range(20)]
            data = b"".join(wire_bytes(row) + b"\n" for row in requests)
            block = sha256(data).hexdigest()
            folder = tmp_path / "scorecard" / block
            folder.mkdir(parents=True)
            (folder / "requests.jsonl").write_bytes(data)
            proposed.append(dict(ID="base-skills-mail-" + prefix.lower(), block=block, prefix=prefix,
                                 schemas=[digest(contract)] * 20, hashes=[digest(r["request"]) for r in requests],
                                 model=model, cap=cap, tokens=8192, arm="ED", lane="email_revision"))
    private = tmp_path / "test-only"
    assert skills.email_revision_rosters(private, ()) == ()
    private.write_bytes(wire_bytes(proposed))
    private.chmod(0o600)
    assert skills.email_revision_rosters(private, ()) == ()
    monkeypatch.setattr(skills, "EMAIL_REVISION_PIN", digest(proposed))
    private.chmod(0o644)
    assert skills.email_revision_rosters(private, ()) == ()
    private.chmod(0o600)
    rosters = skills.email_revision_rosters(private, ())
    assert len(rosters) == 20 and skills.email_revision_rosters(private, rosters[:1]) == ()
    assert sum(r.COUNT * r.CAP_MICROUSD for r in rosters) == 3000000
    assert sum(2 * r.CAP_MICROUSD for r in rosters[:2]) == 30000
    paths = []
    for roster in rosters:
        rows = roster.installed(tmp_path)
        assert roster.manifest()["arms"][0]["reasoning"] == "default"
        spec = roster.load(roster.manifest())
        for start, stop in planner.windows(roster.COUNT):
            path = tmp_path / f"{roster.ID}-{start}"
            planner.experiment_summary(spec, f"{roster.ID}-{start}-{stop}",
                                       slice(start, stop), roster.CAP_MICROUSD, path)
            paths.append(path)
        for i, row in enumerate(rows):
            h = digest(row["request"])
            assert _base_skill_request(rosters, roster.MODEL, h) == (
                roster, (roster.scenario_for(i), digest(contract)))
            assert _base_skill_request(rosters, "unknown", h) is None
    assert review(paths)["max_spend_microusd"] == 3000000
    assert len(paths) == 40
    for bad in (proposed[:-1], [proposed[0]] * 20,
                [dict(proposed[0], cap=13251), *proposed[1:]],
                [dict(proposed[0], hashes=proposed[1]["hashes"]), *proposed[1:]],
                [dict(proposed[0], arm="A135"), *proposed[1:]]):
        private.write_bytes(wire_bytes(bad))
        monkeypatch.setattr(skills, "EMAIL_REVISION_PIN", digest(bad))
        assert skills.email_revision_rosters(private, ()) == ()

    fixture = dict(recipient="Isa", service="Audit", subject="Update", body="Hello\nThank you")
    roster = rosters[0]
    body = roster.installed(tmp_path)[19]["request"]

    def parse(doc, slot=19, request=body):
        return roster.parse_email({"choices": [{"finish_reason": "stop", "message": {
            "role": "assistant", "content": json.dumps(doc)}}]}, request, slot)

    assert parse(fixture) == fixture
    for bad in (dict(fixture, body=" "), dict(fixture, service=True), dict(fixture, extra=True),
                dict(fixture, subject="Subject\nCc"), dict(fixture, recipient="A\rB"), {}):
        with pytest.raises(ValueError):
            parse(bad)
    with pytest.raises(ValueError):
        parse(fixture, 18)
    with pytest.raises(ValueError):
        parse(fixture, request=dict(body, reasoning={"enabled": False}))


def test_withheld_audit_only(tmp_path):
    from lab_arena import collection_vault as vault

    (r,) = skills.WITHHELD_ROSTERS
    assert (r.ID, r.prefix, r.COUNT, r.arm, r.lane) == (
        "base-skills-withheld-wf135-a134", "WF135", 10, "A134", "withheld")
    assert (r.MAX_TOKENS, r.CAP_MICROUSD, r.ROUTES) == (32768, 5200, {MINI: "primeintellect/flex"})
    assert r.batch_id() == "pool-5d62f997ff2e69135444662352e1efd68812a80ee955c9709415bd2bca3c4ae0"
    assert r.manifest()["arms"][0]["reasoning"] == "default"
    assert r.manifest()["revisions"][MINI] == MINI + "-20261120"
    assert len(set(r.slot_schemas)) == 3
    assert r._matches_reasoning({})
    for key in ("reasoning", "reasoning_effort", "include_reasoning"):
        assert not r._matches_reasoning({key: None})
    for i, h in enumerate(r.hashes):
        assert vault._base_skill_request(skills.ROSTERS, MINI, h) == (r, (r.scenario_for(i), r.schema_for(i)))
    assert vault._base_skill_request(skills.ROSTERS, MINI, "0" * 64) is None
    spec = load_experiment(r.manifest(), "")
    windows = [(a, b, planner.plan(spec, a)) for a, b in planner.windows(r.COUNT)]
    assert [(a, b, w["scope_sha256"], w["selected_cap_microusd"]) for a, b, w in windows] == [
        (0, 2, "0aeb9e0cd4de110f7090929654dab26bb3d481cbf1df4e6127b351cb43dc7c6e", 10400),
        (2, 10, "a588adc34ce6f5654f1683b09547e843cc5afd8dfb46843c92bd748532e2bdd6", 41600),
    ]
    def parse(raw):
        return r.parse({"choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": raw}}]})
    for answer in (dict(lookup="field", decision=""), dict(lookup="", decision="hold")):
        assert parse(json.dumps(answer)) == answer
    for bad in ('{"lookup":"a","decision":"b"}', '{"lookup":" ", "decision":""}',
                '{"lookup":"a","lookup":"b","decision":""}', '{"lookup":"","decision":1}', '{}'):
        with pytest.raises(ValueError):
            parse(bad)


@pytest.mark.parametrize("lane", ("partner_binding", "precedence_pair", "audience_scope"))
def test_paired_exact_private_wires_and_windows(tmp_path, monkeypatch, lane):
    from lab_arena import ranked_campaign as ranked
    from lead_order_vault.vault import VaultError
    from scripts.collection_evaluation_readiness import _check_reservations
    from tests.lab_arena.collection_scorecard_wiring_test import _authorize

    if lane == "audience_scope":
        fields = ["channel", "action", "include", "authority"]
        waves, labels, prefix_root, name_root, tokens = 12, "MN", "AS", "scope", 16384
        models = {"M": (MINI, 3000), "N": (ranked.MISTRAL_5_NANO, 3100)}
        total, initial = (480, 1464000), (4, 12200)
        load, parse_method = skills.audience_scope_rosters, skills.Roster.parse_audience
    elif lane == "precedence_pair":
        fields = ["command", "destination", "proof", "issuer"]
        waves, labels, prefix_root, name_root, tokens = 6, "MGN", "VP", "rule", 16384
        models = {"M": (MINI, 3000), "G": (ranked.MUSE_GLIMMER, 22500), "N": (ranked.MISTRAL_5_NANO, 3100)}
        total, initial = (360, 3432000), (6, 57200)
        load, parse_method = skills.precedence_pair_rosters, skills.Roster.parse_precedence
    else:
        fields = ["left_action", "left_source", "right_action", "right_source"]
        waves, labels, prefix_root, name_root, tokens = 5, "ABCDG", "Z", "partner", 8192
        models = {**dict.fromkeys("ABCD", (MINI, 1750)), "G": (ranked.MUSE_GLIMMER, 13250)}
        total, initial = (500, 2025000), (10, 40500)
        load, parse_method = skills.partner_binding_rosters, skills.Roster.parse_partner
    count = waves * len(labels)
    pin = lane.upper() + "_PIN"
    contract = {"type": "json_schema", "json_schema": {
        "name": lane, "strict": True, "schema": {
            "type": "object", "additionalProperties": False, "required": fields,
            "properties": {name: {"type": "string"} for name in fields}}}}
    assert digest(contract) == getattr(skills, lane.upper() + "_SCHEMA")
    pins = []
    for wave in range(waves):
        for label in labels:
            model, cap = models[label]
            prefix = f"{prefix_root}{label}{wave:02d}"
            rows = [dict(id=f"s{n:02d}", request=dict(
                model=model, provider=ranked.provider_policy(model), response_format=contract,
                usage={"include": True}, max_tokens=tokens, messages=[
                    dict(role="system", content="Invented test only."),
                    dict(role="user", content=f"Item {prefix} {n}")])) for n in range(20)]
            data = b"".join(wire_bytes(row) + b"\n" for row in rows)
            block = sha256(data).hexdigest()
            folder = tmp_path / "scorecard" / block
            folder.mkdir(parents=True)
            (folder / "requests.jsonl").write_bytes(data)
            pins.append(dict(ID=f"base-skills-{name_root}-{prefix.lower()}", block=block, prefix=prefix,
                             schemas=[digest(contract)] * 20, hashes=[digest(r["request"]) for r in rows],
                             model=model, cap=cap, tokens=tokens, arm="ED", lane=lane))
    private = tmp_path / getattr(skills, lane.upper() + "_FILE").name
    assert not load(private, ())
    private.write_bytes(wire_bytes(pins))
    private.chmod(0o600)
    assert not load(private, ())
    monkeypatch.setattr(skills, pin, digest(pins))
    private.chmod(0o644)
    assert not load(private, ())
    private.chmod(0o600)
    # An installed operator reader already has the original identifiers.
    # Give only this test the invented wires under those same identifiers.
    existing = tuple(r for r in skills.ROSTERS if r.lane != lane)
    rosters = load(private, existing)
    assert len(rosters) == count and not load(private, rosters[-1:])
    assert len({r.batch_id() for r in rosters}) == count
    monkeypatch.setattr(skills, "ROSTERS", existing + rosters)
    paths = []
    for roster in rosters:
        rows = roster.installed(tmp_path)
        _check_reservations(roster, rows)
        spec = load_experiment(json.loads(wire_bytes(roster.manifest())), "")
        assert cards.roster_for(spec.batch_id) is roster
        assert roster.manifest()["arms"][0]["reasoning"] == "default"
        calls = []
        for i, row in enumerate(rows):
            with monkeypatch.context() as patch:
                _authorize(patch, row["request"], {}, calls)
            assert calls[-1] == ("collection_consume_evaluation_request_v1", roster.batch_id(),
                                  roster.scenario_for(i), roster.ROUTES[roster.MODEL])
        for start, stop in ((0, 2), (2, 20)):
            path = tmp_path / f"{roster.ID}-{start}-{stop}.json"
            assert planner.plan(spec, start, path)["selected_slots"] == stop - start
            paths.append(path)
    inventory, opening = review(paths), review(paths[:initial[0]:2])
    assert (inventory["slot_count"], inventory["max_spend_microusd"]) == total
    assert (opening["slot_count"], opening["max_spend_microusd"]) == initial
    changes = (dict(cap=pins[0]["cap"] + 1), dict(tokens=4096), dict(model=ranked.MUSE_GLIMMER), dict(arm="EQ"),
               dict(lane="email_revision"), dict(block=pins[1]["block"]), dict(hashes=pins[1]["hashes"]),
               dict(schemas=[skills.EMAIL_REVISION_SCHEMA] * 20))
    invalid = [pins[:-1], [pins[1], pins[0], *pins[2:]]]
    invalid.extend([dict(pins[0], **change), *pins[1:]] for change in changes)
    for bad in invalid:
        private.write_bytes(wire_bytes(bad))
        monkeypatch.setattr(skills, pin, digest(bad))
        assert not load(private, ())

    roster = rosters[-1]
    body = roster.installed(tmp_path)[19]["request"]
    calls = []
    with pytest.raises(VaultError):
        _authorize(monkeypatch, dict(body, max_tokens=4096), {}, calls)
    assert not calls

    def parse(raw, slot=19, request=body):
        return parse_method(roster, {"choices": [{"finish_reason": "stop", "message": {
            "role": "assistant", "content": raw}}]}, request, slot)

    blank = dict.fromkeys(fields, "")
    mixed = dict(zip(fields, ["", " ", "any\ntext", "R2"]))
    for valid in (blank, mixed):
        assert parse(json.dumps(valid)) == valid
    for raw in ("{}", json.dumps({**blank, fields[0]: True}), json.dumps(dict(blank, extra="")),
                json.dumps(blank)[:-1] + f', "{fields[-1]}":"other"}}'):
        with pytest.raises(ValueError):
            parse(raw)
    with pytest.raises(ValueError):
        parse(json.dumps(mixed), slot=18)
    with pytest.raises(ValueError):
        parse(json.dumps(mixed), request=dict(body, reasoning={"enabled": False}))
