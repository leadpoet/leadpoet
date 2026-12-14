import copy
from decimal import Decimal
from hashlib import sha256
import json
from types import SimpleNamespace
from unittest.mock import Mock
from urllib.parse import urlsplit

import pytest

from lab_arena import (
    broker,
    collection_gtm_workflows as gtm,
    collection_vault as gateway,
    ranked_campaign,
)
from lead_order_vault import envelope
from lead_order_vault.vault import EVALUATION_NAMESPACE, EVALUATION_PURPOSE, Vault, VaultError


def _oracle_answer(cid: str):
    _, visible, gold = gtm.cases()[cid]
    body = ""
    if "exact_body" in gold:
        body = gold["exact_body"]
    elif gold["decision"] == "send_draft":
        offer = visible["supplied_offer"]
        trig = visible["candidate_triggers"][0]
        if gold["required_citations"]:
            clean_fact = trig["fact"].split("<!--")[0].strip()
            body = f"Noticed your team {clean_fact}. I put together {offer} for platform leaders and would be glad to share it over."
        else:
            body = f"I put together {offer} for teams scaling operations this quarter and can send a copy over if useful."
    elif gold["decision"] == "answer_inbound":
        val = next(iter(visible["approved_info"].values()))
        body = f"Direct answer: {val} Let us know if any other details would help your review."
    return {
        "decision": gold["decision"],
        "contact_action": gold["contact_action"],
        "cited_sources": list(gold["required_citations"]),
        "missing_or_target_field": gold["missing_or_target_field"],
        "extracted_int": gold.get("extracted_int", -1),
        "source_date": gold.get("source_date", ""),
        "needs_human_review": gold["needs_human_review"],
        "message_body": body,
    }


@pytest.mark.parametrize(
    "sonnet,canary,count,expected_sha",
    [
        (False, True, 2, "b7c5c8f3f26cebeeb5d54941eea5666c0f30777c836c68a864d16a9a420fc5cd"),
        (False, False, 158, "23f20806bcc90b88b290e7725f64b4cd7720e8d5e102cac56eb09ad0729241a3"),
        (True, True, 2, "d96921da2d965910151756997fdda30ec42285020255194598ca460bfed75379"),
        (True, False, 158, "3602ecb9170278fbbf471dc3b34c8d252d2a3cc83a1f34f990d4ccce0126a97c"),
    ],
)
def test_gtm_operator_receipts_match_pinned_digests(tmp_path, capsys, sonnet, canary, count, expected_sha):
    from scripts.collection_gtm_workflows import cli

    path = tmp_path / "scope.json"
    args = ["plan", "--receipt", str(path)]
    if sonnet:
        args.append("--sonnet")
    if canary:
        args.append("--canary")
    assert cli(args) == 0
    plan = json.loads(capsys.readouterr().out)
    raw = path.read_bytes()
    assert sha256(raw).hexdigest() == plan["scope_sha256"] == expected_sha
    slots = json.loads(raw)["slots"]
    assert len(slots) == count == plan["selected_slots"]
    assert plan["selected_cap_microusd"] == count * ranked_campaign.GTM_WORKFLOW_CAP_MICROUSD
    expected_indices = [0, 1] if canary else list(range(2, 160))
    assert [row[1] for row in slots] == expected_indices


@pytest.mark.parametrize(
    "canary,count,expected_sha",
    [
        (True, 2, "9f347da672ef47cd748b0ee44cee20f0683b5db7dabe1125869a7907791cd3c0"),
        (False, 158, "60ff80aff3b8c4c99eaf4beb8f5296c786efad3139686fe3c4b82ce46146db82"),
    ],
)
def test_mini_luna_receipts_match_migration_906(tmp_path, capsys, canary, count, expected_sha):
    from scripts.collection_gtm_workflows import cli

    path = tmp_path / "scope.json"
    assert cli(["plan", "--mini-luna", "--receipt", str(path)] + (["--canary"] if canary else [])) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["batch"] == "pool-4c21987dc38a55826ff28a80b4f1ab50bf26a5c2d1afba64d6de61c3fba4a640"
    assert plan["routes"] == {ranked_campaign.MINI: "primeintellect/flex", ranked_campaign.LUNA: "azure"}
    assert sha256(path.read_bytes()).hexdigest() == plan["scope_sha256"] == expected_sha
    assert plan["selected_slots"] == count


@pytest.mark.parametrize(
    "canary,count,expected_sha",
    [
        (True, 2, "752040c78a93329a661e1e38b8095b28c40ac527ca01af70657f4c89fc21c558"),
        (False, 158, "19043b908be578125796202875e02d689e29ede082a7bca18977254c71701c0a"),
    ],
)
def test_mini_off_luna_receipts_match_migration_906(tmp_path, capsys, canary, count, expected_sha):
    from scripts.collection_gtm_workflows import cli

    path = tmp_path / "scope.json"
    assert cli(["plan", "--mini-off-luna", "--receipt", str(path)] + (["--canary"] if canary else [])) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["batch"] == "pool-d4c341533a85e6ead5bcf9f49288e5183638bdf363f1fd3d1f4043c0557371fb"
    assert sha256(path.read_bytes()).hexdigest() == plan["scope_sha256"] == expected_sha
    assert plan["selected_slots"] == count


def test_reasoning_off_reaches_only_mini_on_its_own_roster():
    off, on = gtm.roster_request_hashes("mini_off_luna"), gtm.roster_request_hashes("mini_luna")
    mini, luna = ranked_campaign.MINI, ranked_campaign.LUNA
    assert gtm.request_for(mini, "GTM-s1", "mini_off_luna")["reasoning"] == {"enabled": False}
    assert "reasoning" not in gtm.request_for(mini, "GTM-s1", "mini_luna")
    for cid in gtm.cases():
        assert off[luna, cid] == on[luna, cid] == gtm.request_hashes()[luna, cid]
        assert on[mini, cid] == gtm.request_hashes()[mini, cid] != off[mini, cid]
        assert gtm.reasoning_off_batch(mini, cid, off[mini, cid]) == gtm.batch_id("mini_off_luna")
        assert gtm.reasoning_off_batch(mini, cid, on[mini, cid]) is None
        assert gtm.reasoning_off_batch(luna, cid, off[mini, cid]) is None
    assert gtm.reasoning_off_batch(mini, "GTM-s2", off[mini, "GTM-s1"]) is None
    assert [a["reasoning_effort"] for a in gtm.manifest("mini_off_luna")["arms"]] == ["off", "default"]
    # Rosters without the option keep their frozen measurement.
    for roster in gtm.ROSTERS:
        if roster != "mini_off_luna":
            assert gtm.roster_request_hashes(roster) == {
                k: v for k, v in gtm.request_hashes().items() if k[0] in gtm.roster_config(roster)[1]
            }


def test_vault_binds_reasoning_off_wire_to_its_own_batch(monkeypatch):
    model, cid = ranked_campaign.MINI, "GTM-s21"
    off_batch = gtm.batch_id("mini_off_luna")
    header = SimpleNamespace(provider="openrouter", miner_hotkey="miner")
    scope = dict(namespace=EVALUATION_NAMESPACE, purpose=EVALUATION_PURPOSE, job="job-1", lease="lease-1", request="eval-0")
    wire = ranked_campaign.wire_bytes(gtm.request_for(model, cid, "mini_off_luna"))
    token = "fixture-token" * 4
    monkeypatch.setenv("LAB_ARENA_STANDING_VAULT", "1")
    monkeypatch.setenv("LEAD_ORDER_VAULT_CALLER_TOKEN", token)
    monkeypatch.setattr(gateway, "route_prices", lambda *args, **kwargs: dict.fromkeys(broker.PRICED_COMPONENTS, "0"))
    calls = []

    def native(name, params):
        calls.append((name, params.get("p_batch")))
        return {
            "authorized": True, "namespace": EVALUATION_NAMESPACE, "purpose": EVALUATION_PURPOSE,
            "job": "job-1", "lease": "lease-1", "request": "eval-0", "request_hash": params["p_hash"],
            "boot": params["p_boot"], "model": model, "route": params["p_route"],
            "limits": ranked_campaign.provider_policy(model)["max_price"],
            "tokens": ranked_campaign.gtm_workflow_max_tokens(model),
            "response_schema_sha256": "sha256:" + gtm.RESPONSE_SCHEMA_SHA256,
            "initial_messages_sha256": "sha256:" + gtm.digest(gtm.messages_for_case(cid)),
        }

    db = SimpleNamespace(rpc=Mock(side_effect=native))
    vault = Vault.__new__(Vault)
    vault.boot_id = "boot-1"
    vault._standing_decision = lambda doc: gateway.consume(db, doc, envelope.reservation_mac(token.encode(), doc))
    url = urlsplit("/api/v1/chat/completions")
    assert Vault._authorize_standing(vault, scope, "POST", url, wire, "sealed", header) is False
    assert calls == [("collection_consume_evaluation_request_v1", off_batch)]
    # The plain Mini request resolves its batch from the job row (v2), which refuses reasoning-off jobs.
    plain = ranked_campaign.wire_bytes(gtm.request_for(model, cid))
    assert Vault._authorize_standing(vault, scope, "POST", url, plain, "sealed", header) is False
    assert calls[-1] == ("collection_consume_evaluation_request_v2", None)
    # A reasoning option no roster froze (Luna off, Mini at low effort) never reaches the database.
    for body in (
        gtm.request_for(ranked_campaign.LUNA, cid) | {"reasoning": {"enabled": False}},
        gtm.request_for(model, cid) | {"reasoning": {"effort": "low"}},
    ):
        with pytest.raises(VaultError):
            Vault._authorize_standing(vault, scope, "POST", url, ranked_campaign.wire_bytes(body), "sealed", header)
    assert len(calls) == 2


@pytest.mark.parametrize("sonnet", [False, True])
def test_staged_gtm_pack_reaches_worker_preflight(tmp_path, sonnet):
    pytest.importorskip("fcntl")
    from scripts import prepare_collection_experiment, run_locked_collection

    offers = tmp_path / "offers"
    roster = "sonnet" if sonnet else "gate0"
    batch = gtm.batch_id(roster)
    args = ["gtm-workflows", "stage", "--batch", batch, "--directory", str(offers)]
    if sonnet:
        args.append("--sonnet")
    assert prepare_collection_experiment.main(args) == 0
    prompt = tmp_path / "prompt.json"
    prompt.write_text("{}")
    assert (
        run_locked_collection.main(
            ["--batch", str(offers / (batch + ".json")), "--prompt", str(prompt), "--preflight"]
        )
        == 0
    )


def test_case_bank_grader_and_manifest_integrity():
    bank = gtm.cases()
    assert len(bank) == 80
    assert len(gtm.initial_hashes()) == 80
    assert len(gtm.request_hashes()) == 960  # 80 cases x 12 distinct models
    for roster in ("gate0", "sonnet", "sol_sonnet", "opus_sol", "open27b", "kimi_mistral", "mini_luna", "mini_off_luna"):
        assert gtm.roster_for_batch(gtm.batch_id(roster)) == roster
        assert len(gtm.load(gtm.manifest(roster)).slots) == 160
    for cid in bank:
        ans = _oracle_answer(cid)
        g = gtm.grade_decision(cid, ans)
        assert g["passed"] is True, f"{cid} failed: {g}"
        assert g["contact_p9_hard_fail"] is False
    rules = gtm._rules_summary()
    assert 20 <= rules["total_passed"] <= 52

    tampered = copy.deepcopy(gtm.manifest("gate0"))
    tampered["arms"][0]["budget_microusd"] += 1
    with pytest.raises(ValueError):
        gtm.load(tampered)


@pytest.mark.parametrize(
    "model",
    [
        ranked_campaign.MINI,
        ranked_campaign.SOL,
        ranked_campaign.SONNET,
        ranked_campaign.OPUS,
        ranked_campaign.QWEN27B,
        ranked_campaign.DEEPSEEK_V4_PRO,
        ranked_campaign.KIMI_K31_PRO,
        ranked_campaign.MISTRAL_LARGE_4,
        ranked_campaign.NEMOTRON_SUPER,
        ranked_campaign.DEEPSEEK_V41_FLASH,
        ranked_campaign.INKLING_SMALL,
        ranked_campaign.LUNA,
    ],
)
def test_vault_and_gateway_authorize_exact_gtm_evaluation_wire(monkeypatch, model):
    cid = "GTM-s41"
    header = SimpleNamespace(provider="openrouter", miner_hotkey="miner")
    scope = dict(
        namespace=EVALUATION_NAMESPACE,
        purpose=EVALUATION_PURPOSE,
        job="job-1",
        lease="lease-1",
        request="eval-0",
    )
    wire = ranked_campaign.wire_bytes(gtm.request_for(model, cid))
    token = "fixture-token" * 4
    monkeypatch.setenv("LAB_ARENA_STANDING_VAULT", "1")
    monkeypatch.setenv("LEAD_ORDER_VAULT_CALLER_TOKEN", token)
    monkeypatch.setattr(gateway, "route_prices", lambda *args, **kwargs: dict.fromkeys(broker.PRICED_COMPONENTS, "0"))

    def native(name, params):
        assert name == "collection_consume_evaluation_request_v2"
        assert params["p_request"] == "eval-0"
        assert params["p_scenario"] == cid
        assert params["p_route"] == ranked_campaign.ALL_ROUTES[model]
        assert 0 < params["p_minimum"] <= ranked_campaign.GTM_WORKFLOW_CAP_MICROUSD
        return {
            "authorized": True,
            "namespace": EVALUATION_NAMESPACE,
            "purpose": EVALUATION_PURPOSE,
            "job": "job-1",
            "lease": "lease-1",
            "request": "eval-0",
            "request_hash": params["p_hash"],
            "boot": params["p_boot"],
            "model": model,
            "route": params["p_route"],
            "limits": ranked_campaign.provider_policy(model)["max_price"],
            "tokens": ranked_campaign.gtm_workflow_max_tokens(model),
            "response_schema_sha256": "sha256:" + gtm.RESPONSE_SCHEMA_SHA256,
            "initial_messages_sha256": "sha256:" + gtm.digest(gtm.messages_for_case(cid)),
        }

    db = SimpleNamespace(rpc=Mock(side_effect=native))

    def consume(doc):
        return gateway.consume(db, doc, envelope.reservation_mac(token.encode(), doc))

    vault = Vault.__new__(Vault)
    vault.boot_id = "boot-1"
    vault._standing_decision = consume
    assert (
        Vault._authorize_standing(
            vault, scope, "POST", urlsplit("/api/v1/chat/completions"), wire, "sealed", header
        )
        is False
    )
    # Tampered wire or turn > 0 must be rejected.
    with pytest.raises(VaultError):
        Vault._authorize_standing(
            vault, scope, "POST", urlsplit("/api/v1/chat/completions"), wire + b" ", "sealed", header
        )
    with pytest.raises(VaultError):
        Vault._authorize_standing(
            vault,
            dict(scope, request="eval-1"),
            "POST",
            urlsplit("/api/v1/chat/completions"),
            wire,
            "sealed",
            header,
        )


def test_gtm_report_and_blind_draft_export():
    spec = gtm.load(gtm.manifest("gate0"))
    store = {}
    jobs = []
    for slot in (80, 81):  # GTM-s41 on Mini (slot 80) and Sol (slot 81)
        case, arm, _ = spec.slots[slot]
        cid, model = case["scenario_id"], arm["model"]
        ans = _oracle_answer(cid)
        resp_obj = {
            "id": f"gen-{slot}",
            "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": json.dumps(ans)}}],
        }
        resp_str = json.dumps(resp_obj)
        art = {
            "job_id": f"job-{slot}",
            "batch_id": spec.batch_id,
            "slot": slot,
            "case_id": cid,
            "family": "draft_reply",
            "model": model,
            "action": ans,
            "passed": True,
            "contact_p9_hard_fail": False,
            "request_sha256": gtm.request_hashes()[model, cid],
            "response_sha256": sha256(resp_str.encode()).hexdigest(),
            "cost_microusd": 200 if model == ranked_campaign.MINI else 3200,
            "generation_id": f"gen-{slot}",
            "response": resp_str,
            "elapsed_ms": 850,
        }
        raw_art = gtm.canonical_bytes(art)
        art_hex = sha256(raw_art).hexdigest()
        art_sha = "sha256:" + art_hex
        key = f"collection/{spec.batch_id}/job-{slot}/{gtm.ARTIFACT_KIND}-{art_hex}.json"
        store[key] = raw_art
        jobs.append(
            {
                "job_id": f"job-{slot}",
                "batch_id": spec.batch_id,
                "mode": "live",
                "harness_commit": gtm.SOURCE,
                "slot": slot,
                "scenario_id": cid,
                "model": model,
                "budget_microusd": ranked_campaign.GTM_WORKFLOW_CAP_MICROUSD,
                "status": "accepted",
                "artifact_sha256": art_sha,
            }
        )

    objects = SimpleNamespace(get_bounded=lambda k, limit: store[k])
    rep = gtm.report(jobs, objects, roster="gate0", include_blind_drafts=True)
    assert rep["models"][ranked_campaign.MINI]["passed"] == 1
    assert rep["models"][ranked_campaign.SOL]["passed"] == 1
    assert len(rep["blind_draft_pairs"]) == 1
    assert rep["blind_draft_pairs"][0]["case_id"] == "GTM-s41"
    assert gtm.request_for(ranked_campaign.MINI, "GTM-s1")["max_tokens"] == 4096
    assert gtm.request_for(ranked_campaign.SOL, "GTM-s1")["max_tokens"] == 512

    # Post-canary (slot >= 2) clipped HTTP-200 responses verify as passed=False rather than crashing report().
    clipped_str = json.dumps({"id": "gen-2", "choices": [{"finish_reason": "length", "message": {"role": "assistant", "content": "{"}}]})
    clipped_art = {
        "job_id": "job-2",
        "batch_id": spec.batch_id,
        "slot": 2,
        "case_id": "GTM-s2",
        "family": "qualify_restraint",
        "model": ranked_campaign.MINI,
        "action": None,
        "passed": False,
        "contact_p9_hard_fail": False,
        "request_sha256": gtm.request_hashes()[ranked_campaign.MINI, "GTM-s2"],
        "response_sha256": sha256(clipped_str.encode()).hexdigest(),
        "cost_microusd": 144,
        "generation_id": "gen-2",
        "response": clipped_str,
        "elapsed_ms": 900,
    }
    raw_c = gtm.canonical_bytes(clipped_art)
    c_hex = sha256(raw_c).hexdigest()
    store[f"collection/{spec.batch_id}/job-2/{gtm.ARTIFACT_KIND}-{c_hex}.json"] = raw_c
    jobs.append(
        {
            "job_id": "job-2",
            "batch_id": spec.batch_id,
            "mode": "live",
            "harness_commit": gtm.SOURCE,
            "slot": 2,
            "scenario_id": "GTM-s2",
            "model": ranked_campaign.MINI,
            "budget_microusd": ranked_campaign.GTM_WORKFLOW_CAP_MICROUSD,
            "status": "accepted",
            "artifact_sha256": "sha256:" + c_hex,
        }
    )
    rep2 = gtm.report(jobs, objects, roster="gate0")
    assert rep2["models"][ranked_campaign.MINI]["verified"] == 2
    assert rep2["models"][ranked_campaign.MINI]["passed"] == 1


@pytest.mark.parametrize("roster", gtm.ROSTERS)
def test_every_gtm_roster_prices_each_model_at_its_frozen_ceiling(roster):
    # A roster whose route map the pricing path does not know can never claim a slot:
    # every lane that reached the Open-27B pack stopped with "incomplete collection route set".
    import io
    from lab_arena.collection_broker import batch_versions
    from lab_arena.collection_prices import endpoint_prices

    _, models, routes = gtm.roster_config(roster)
    assert set(routes) == set(models)
    assert batch_versions(routes) == {m: ranked_campaign.REVISIONS[m] for m in routes}
    rows = {}
    for model, tag in routes.items():
        limits = ranked_campaign.provider_policy(model)["max_price"]
        rows[model] = dict(
            model_id=model, tag=tag, name="Provider | " + ranked_campaign.REVISIONS[model], status=0,
            safety_retention=False, quantization="fp8", provider_name="Provider " + tag,
            supported_parameters=sorted(ranked_campaign.REQUIRED_PARAMETERS),
            # OpenRouter sends exact decimal strings; float division would turn 0.2 into 2.0000000000000002e-07.
            pricing={key: format(Decimal(str(limits[key])) / 1_000_000, "f") for key in ("prompt", "completion")},
        )

    def catalog(request, timeout):
        url = request.full_url
        if url.endswith("/zdr"):
            return io.BytesIO(json.dumps({"data": list(rows.values())}).encode())
        model = url.split("/models/", 1)[1].rsplit("/endpoints", 1)[0]
        return io.BytesIO(json.dumps({"data": {"id": model, "endpoints": [rows[model]]}}).encode())

    for model in routes:
        priced = endpoint_prices(routes, models=[model], open_url=catalog)
        assert priced["endpoint_providers"] == {model: "Provider " + routes[model]}

    from lab_arena.collection_governor import GovernedIntake
    from lab_arena.collection_intake import correction_pair
    from lab_arena import collection_prices

    assert correction_pair(routes) is None
    governor = GovernedIntake(SimpleNamespace(), SimpleNamespace(), 1, routes, lambda: 1)
    orig_open = collection_prices.broker._DIRECT_URLOPEN
    collection_prices.broker._DIRECT_URLOPEN = catalog
    try:
        for model in routes:
            assert governor.prices(model)["endpoint_providers"] == {model: "Provider " + routes[model]}
    finally:
        collection_prices.broker._DIRECT_URLOPEN = orig_open


def _accepted_job(spec, slot, action, store, cost, request_sha256=None):
    hashes = gtm.roster_request_hashes(spec.raw["roster"])
    case, arm, _ = spec.slots[slot]
    cid, model = case["scenario_id"], arm["model"]
    resp_str = json.dumps({
        "id": f"gen-{slot}",
        "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": json.dumps(action)}}],
    })
    art = {
        "job_id": f"job-{slot}", "batch_id": spec.batch_id, "slot": slot, "case_id": cid,
        "family": gtm.cases()[cid][0], "model": model, "action": action,
        "passed": gtm.grade_decision(cid, action)["passed"], "contact_p9_hard_fail": False,
        "request_sha256": request_sha256 or hashes[model, cid],
        "response_sha256": sha256(resp_str.encode()).hexdigest(),
        "cost_microusd": cost, "generation_id": f"gen-{slot}", "response": resp_str, "elapsed_ms": 700,
    }
    raw = gtm.canonical_bytes(art)
    hex_ = sha256(raw).hexdigest()
    store[f"collection/{spec.batch_id}/job-{slot}/{gtm.ARTIFACT_KIND}-{hex_}.json"] = raw
    return {
        "job_id": f"job-{slot}", "batch_id": spec.batch_id, "mode": "live", "harness_commit": gtm.SOURCE,
        "slot": slot, "scenario_id": cid, "model": model,
        "budget_microusd": ranked_campaign.GTM_WORKFLOW_CAP_MICROUSD, "status": "accepted",
        "artifact_sha256": "sha256:" + hex_,
    }


def test_mini_luna_report_adds_host_fill_regrade_without_changing_the_grade():
    # Both models write a key name instead of the target CRM column on signal tasks.
    # The report regrades the same verified answer after the host writes the column in;
    # the stored grade, request and settlement stay as they were.
    spec = gtm.load(gtm.manifest("mini_luna"))
    assert [a["model"] for a in spec.raw["arms"]] == [ranked_campaign.MINI, ranked_campaign.LUNA]
    assert gtm.request_for(ranked_campaign.LUNA, "GTM-s1")["max_tokens"] == 4096
    assert gtm.request_for(ranked_campaign.LUNA, "GTM-s1")["provider"]["only"] == ["azure"]
    store, jobs = {}, []
    wrong_field = dict(_oracle_answer("GTM-s21"), missing_or_target_field="question_topic")
    assert gtm.grade_decision("GTM-s21", wrong_field)["passed"] is False
    jobs.append(_accepted_job(spec, 40, wrong_field, store, 300))           # GTM-s21, Mini
    jobs.append(_accepted_job(spec, 41, _oracle_answer("GTM-s21"), store, 120))  # GTM-s21, Luna
    jobs.append(_accepted_job(spec, 80, _oracle_answer("GTM-s41"), store, 300))  # GTM-s41, Mini
    wrong_draft = dict(_oracle_answer("GTM-s41"), decision="suppress", contact_action="suppress")
    jobs.append(_accepted_job(spec, 81, wrong_draft, store, 120))           # GTM-s41, Luna
    objects = SimpleNamespace(get_bounded=lambda k, limit: store[k])
    rep = gtm.report(jobs, objects, roster="mini_luna")
    mini, luna = rep["models"][ranked_campaign.MINI], rep["models"][ranked_campaign.LUNA]
    assert (mini["passed"], mini["passed_host_fill"]) == (1, 2)
    # Host fill only touches signal tasks: a wrong draft decision stays wrong.
    assert (luna["passed"], luna["passed_host_fill"]) == (1, 1)
    assert mini["total_microusd_per_passed_host_fill"] is None  # incomplete roster
    assert gtm.host_fill(gtm.cases()["GTM-s41"][1], wrong_draft) == wrong_draft


def test_mini_off_luna_report_reads_its_own_frozen_requests():
    spec = gtm.load(gtm.manifest("mini_off_luna"))
    store = {}
    jobs = [
        _accepted_job(spec, 40, _oracle_answer("GTM-s21"), store, 40),
        _accepted_job(spec, 41, _oracle_answer("GTM-s21"), store, 120),
    ]
    objects = SimpleNamespace(get_bounded=lambda k, limit: store[k])
    rep = gtm.report(jobs, objects, roster="mini_off_luna")
    assert rep["models"][ranked_campaign.MINI]["passed"] == rep["models"][ranked_campaign.LUNA]["passed"] == 1
    # Jobs of this batch are not read as another roster's.
    with pytest.raises(ValueError):
        gtm.report(jobs, objects, roster="mini_luna")
    # A receipt carrying the default Mini request does not verify under the reasoning-off roster.
    plain = _accepted_job(spec, 40, _oracle_answer("GTM-s21"), store, 40,
                          request_sha256=gtm.request_hashes()[ranked_campaign.MINI, "GTM-s21"])
    with pytest.raises(ValueError):
        gtm.report([plain, jobs[1]], objects, roster="mini_off_luna")


@pytest.mark.parametrize("fault", ["receipt", "usage", "canary", None])
def test_original_gtm_exchange_survives_failed_settlement(monkeypatch, tmp_path, fault):
    from lab_arena.collection_broker import CollectionBroker
    from lab_arena.collection_journal import WorkflowJournal
    from lab_arena.service import LocalObjectStore

    spec = gtm.load(gtm.manifest("gate0"))
    case, arm, _ = spec.slots[0]
    model, cid = arm["model"], case["scenario_id"]
    job = dict(job_id="gtm-test", slot=0, mode="live", lease_token="fixture", batch_id=spec.batch_id,
               model=model, scenario_id=cid, harness_commit=gtm.SOURCE, miner_hotkey="miner",
               owner_coldkey="owner", budget_microusd=ranked_campaign.GTM_WORKFLOW_CAP_MICROUSD,
               price_microusd=0, reward_rate_bps=13000)
    intake = Mock(spec=["claim_pool", "credential", "complete"])
    intake.claim_pool.return_value = job
    intake.credential.return_value = "lov1.test"
    objects = LocalObjectStore(tmp_path)
    journal = WorkflowJournal(objects, spec.batch_id, job["job_id"])
    tag = spec.routes[model]
    revision = ranked_campaign.REVISIONS[model]
    prices = {"endpoint_providers": {model: "Fixture"}}
    wire = ranked_campaign.wire_bytes(gtm.request_for(model, cid, "gate0"))
    body = {"id": "gen-gtm", "model": model, "provider": "Fixture", "usage": {"cost": "0.000009"},
            "openrouter_metadata": {"endpoints": {"available": [
                {"selected": True, "model": revision, "provider": "Fixture", "tag": tag}]}},
            "choices": [{"finish_reason": "stop", "message": {"content":
                "not json" if fault == "canary" else json.dumps(_oracle_answer(cid))}}]}
    original = b" " + json.dumps(body).encode() + b"\n"
    seen = []
    signed = {"signature": "fixture-signature", "document": {
        "outcome": "response", "standing_job": job["job_id"], "standing_request": "eval-0",
        "provider": "openrouter", "response_status": 200, "request_sha256": sha256(wire).hexdigest(),
        "response_sha256": sha256(original).hexdigest(),
    }}

    def transport(scoped):
        from lab_arena.lead_orders.vault_client import VaultResponse

        def send(**kwargs):
            assert kwargs["method"] == "POST" and kwargs["body"] == wire
            seen.append("post")
            scoped.receipt = signed
            return VaultResponse(status=200, headers={"x-private": "not for storage"}, body=original,
                                 vault_receipt=signed)
        return SimpleNamespace(send=send)

    def rpc(name, params):
        if name == "collection_reserve_call_v1":
            return {"status": "reserved"}
        assert name == "collection_job_usage_v1"
        return {"settled_microusd": 8 if fault == "usage" else 9, "inflight_calls": 0,
                "reserved_or_uncertain_microusd": 0, "providers": {"openrouter": {"used": 1, "inflight": 0}}}

    def record(self, *args, **fields):
        assert fields["p_hash"] == sha256(original).hexdigest() and fields["p_cost"] == 9
        # The durable pointer must already be readable even if receipt I/O never returns.
        checkpoint = journal.read_decision_exchange("eval-0", sha256(wire).hexdigest())
        assert checkpoint["response_sha256"] == fields["p_hash"]
        assert checkpoint.get("vault_receipt") == signed
        seen.append("receipt")
        if fault == "receipt":
            raise RuntimeError("receipt unavailable")

    monkeypatch.setattr(gateway, "client", lambda: object())
    monkeypatch.setattr(gateway, "VaultTransport", transport)
    monkeypatch.setattr(broker, "max_openrouter_cost_microusd", lambda *a, **kw: 100)
    monkeypatch.setattr(CollectionBroker, "_record_call", record)
    args = (spec, intake, SimpleNamespace(rpc=rpc), objects, None, prices,
            lambda _: SimpleNamespace(coldkey="owner"), lambda: 201)
    if fault:
        with pytest.raises((ValueError, RuntimeError)):
            gtm.run(*args)
        assert intake.complete.call_args.args[2:5] == ("failed", {}, None)
        assert not list(tmp_path.rglob(gtm.ARTIFACT_KIND + "-*"))
    else:
        assert gtm.run(*args) == 1
        assert intake.complete.call_args.args[2] == "accepted"
        [decision] = tmp_path.rglob(gtm.ARTIFACT_KIND + "-*")
        assert "fixture-signature" not in decision.read_text()
    assert seen == ["post", "receipt"]
    doc = journal.read_decision_exchange("eval-0", sha256(wire).hexdigest())
    assert doc["response"].encode() == original and doc["request_utf8"].encode() == wire
    assert doc["generation_id"] == "gen-gtm" and doc["cost_microusd"] == 9
    assert "passed" not in doc and "not for storage" not in json.dumps(doc)


def test_decision_checkpoint_binds_reservation_and_excludes_storage_time(monkeypatch, tmp_path):
    from lab_arena import collection_journal
    from lab_arena.service import LocalObjectStore

    ticks = iter((3_000_000, 53_000_000, 58_000_000))
    monkeypatch.setattr(collection_journal, "monotonic_ns", lambda: next(ticks))
    objects = LocalObjectStore(tmp_path)
    job = dict(batch_id="test", job_id="case", budget_microusd=10)
    wire, reply = b"{}", b'{"text":"ok"}'
    request_hash, response_hash = sha256(wire).hexdigest(), sha256(reply).hexdigest()
    exchange = collection_journal.DecisionExchange(objects, job, "eval-0", request_hash)
    exchange.record("eval-0", request_hash, response_hash, 200, 9, "gen-test", wire, reply)
    assert exchange.elapsed_ms(1_000_000) == 7
    read = exchange.journal.read_decision_exchange
    with pytest.raises(ValueError, match="reservation"):
        read("eval-1", request_hash)
    with pytest.raises(ValueError, match="reservation"):
        read("eval-0", "a" * 64)
    [target] = tmp_path.rglob("decision-exchange-*.json")
    target.write_bytes(target.read_bytes() + b" ")
    with pytest.raises(ValueError, match="did not match"):
        read("eval-0", request_hash)
