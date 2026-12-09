import copy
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
        (False, True, 2, "caa2bf7e0c265a80265c6c79e804123cb7dcfe26589e2f5adff3c755d0a879ce"),
        (False, False, 158, "db0b63e68b78b54cf4ba122c296714ac9e41748ab8de2224a2e76936f523889b"),
        (True, True, 2, "0ade716ff53daa5b729b24b29d6c79037192258efbf5f4d91c79d5d96f8d8a35"),
        (True, False, 158, "5fa6ba2f1362e8c56a29693e887e640f19618d45b6eb44a0187bdd4d8d373f15"),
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
    assert len(gtm.request_hashes()) == 240  # 80 cases x 3 distinct models (Mini, Sol, Sonnet)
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
    [ranked_campaign.MINI, ranked_campaign.SOL, ranked_campaign.SONNET],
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
    monkeypatch.setattr(gateway, "route_prices", lambda *args: dict.fromkeys(broker.PRICED_COMPONENTS, "0"))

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
            "tokens": ranked_campaign.GTM_WORKFLOW_MAX_TOKENS,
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
