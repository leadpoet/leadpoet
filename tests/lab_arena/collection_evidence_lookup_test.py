"""Company evidence lookups without any network: grant, vault gate, runner, compiler and export."""

from __future__ import annotations

import json
import time
from types import SimpleNamespace
from zipfile import ZipFile

import pytest

from lab_arena import collection_evidence_lookup as ev, collection_vault, contracts, deepline_catalog
from lab_arena.collection_broker import CollectionCallError, ReservationExceedsBudget
from lab_arena.collection_pool import RESEARCH_BATCH_RATE, pool_target_microusd
from lab_arena.collection_research_capture import ResearchGrant
from lead_order_vault import envelope
from scripts import prepare_evidence_lookup_packs as compiler

PROMPT = {"prompt": "company evidence"}
APPROVALS = {k: "sha256:" + str(i) * 64 for i, k in enumerate(sorted(ev.APPROVALS), 1)}
DOMAINS = ["acme.com", "globex.co.uk"]
TOKEN = "t" * 40


def _row(tool, provider, usd, props):
    return {"toolId": tool, "provider": provider, "categories": ["company_enrich"],
            "description": "Public company records by domain.", "connected": True, "credentialStatus": "managed",
            "billingSource": "deepline_credits",
            "pricing": {"unit": "call", "usdPerUnit": usd, "creditsPerUnit": usd * 10, "currency": "USD"},
            "inputSchema": {"type": "object", "properties": props, "required": [next(iter(props))]}}


def catalog():
    dom, page, flag = {"type": "string", "maxLength": 253}, {"type": "integer", "minimum": 1, "maximum": 100}, {"type": "boolean"}
    return deepline_catalog.freeze_catalog({"tools": [
        _row(ev.TOOLS["info"], "peopledatalabs", 0.1, {"domain": dom, "titlecase": flag}),
        _row(ev.TOOLS["news"], "predictleads", 0.056, {"company_id_or_domain": dom, "limit": page}),
        _row(ev.TOOLS["jobs"], "predictleads", 0.056, {"company_id_or_domain": dom, "active_only": flag, "page": page, "limit": page}),
        _row(ev.TOOLS["tech"], "predictleads", 0.056, {"company_id_or_domain": dom, "page": page, "limit": page}),
    ]})


@pytest.fixture
def block(tmp_path, monkeypatch):
    out = tmp_path / "block"
    result = compiler.compile_evidence_block(domains=DOMAINS, catalog=catalog(), prompt=PROMPT, approvals=APPROVALS,
                                             expires_at=int(time.time()) + 3600, output_dir=out)
    grant_path = out / "grants" / f"{result['batch_id']}.json"
    monkeypatch.setenv("LAB_ARENA_COLLECTION_RESEARCH_GRANT_FILE", str(grant_path))
    monkeypatch.setenv("LAB_ARENA_COLLECTION_RESEARCH_GRANT_SHA256", result["grant_sha256"])
    pack = json.loads((out / "packs" / f"{result['batch_id']}.json").read_text())
    return SimpleNamespace(result=result, out=out, grant=ev.EvidenceGrant.deployed(),
                           index=json.loads((out / "index.json").read_text()), pack=pack,
                           spec=ev.load_evidence_pack(pack, PROMPT))


# --- grant -----------------------------------------------------------------------------------


def test_compiled_block_grant_round_trips_and_binds_each_slot(block):
    grant, doc = block.grant, block.grant.document
    assert block.result["harness_commit"] == ev.EVIDENCE_LOOKUP_REV == ev.PLAN_SHA256[7:47]
    assert doc["batch_id"] == block.spec.batch_id and len(grant.slots) == 2 and len(grant.by_hash) == 8
    assert set(doc["approvals"]) == {"delegated_funding", "source_reuse", "personal_data"}
    assert ev.EvidenceGrant(json.loads(json.dumps(doc)), grant.sha256).document == doc
    assert set(block.pack["scenario_ids"]) == set(grant.slots) == set(block.index)
    requests = ev.frozen_requests("acme.com", catalog())
    assert requests["jobs"]["payload"] == {"company_id_or_domain": "acme.com", "active_only": True, "page": 1, "limit": 100}
    assert grant.scenario_for_request(ev.TOOLS["info"], ev.request_hash(requests["info"])) == ev.scenario_for("acme.com")


@pytest.mark.parametrize("change", [
    lambda d: d.update(extra=1),
    lambda d: d["approvals"].update(provider_zero_retention="sha256:" + "a" * 64),
    lambda d: d.update(payer_selection="pinned"),
    lambda d: d.update(plan_sha256="sha256:" + "0" * 64),
    lambda d: d["slots"][1]["request_hashes"].update(info=d["slots"][0]["request_hashes"]["info"]),
    lambda d: d["slots"][0].update(scenario_id="research-evidence-" + "0" * 16),
    lambda d: d["slots"].extend(dict(d["slots"][0], domain=f"c{i}.com", scenario_id=ev.scenario_for(f"c{i}.com"),
                                     request_hashes={s: "sha256:%064x" % (i * 4 + n) for n, s in enumerate(ev.STEPS)})
                                for i in range(250)),
])
def test_evidence_grant_refuses_changed_documents(block, change):
    doc = json.loads(json.dumps(block.grant.document))
    change(doc)
    with pytest.raises(ValueError):
        ev.EvidenceGrant(doc, contracts.document_hash(doc))
    with pytest.raises(ValueError):  # The deployment pin also binds the exact document.
        ev.EvidenceGrant(doc, block.grant.sha256)


# --- vault gate ------------------------------------------------------------------------------


class RecordingDatabase:
    def __init__(self):
        self.calls = []

    def rpc(self, name, params):
        self.calls.append((name, params))
        return {"authorized": True, "request_hash": params["p_hash"], "boot": params["p_boot"]}


def tool_document(tool, params_hash):
    return {"job": "00000000-0000-4000-8000-000000000001", "lease": "sha256:" + "1" * 64, "request": "evidence-info",
            "boot": "boot-1", "envelope_hash": "e" * 64, "hotkey": "5" + "A" * 47, "request_hash": "f" * 64,
            "tool": tool, "parameters_hash": params_hash}


def consume(document):
    database = RecordingDatabase()
    collection_vault.consume(database, document, envelope.reservation_mac(TOKEN.encode(), document))
    return database.calls


@pytest.fixture
def vault(monkeypatch):
    monkeypatch.setenv("LAB_ARENA_STANDING_VAULT", "1")
    monkeypatch.setenv("LEAD_ORDER_VAULT_CALLER_TOKEN", TOKEN)


def test_vault_gate_binds_each_request_to_its_own_slot(block, vault):
    for domain in DOMAINS:
        for step, params in ev.frozen_requests(domain, catalog()).items():
            ((name, args),) = consume(tool_document(params["tool"], ev.request_hash(params)))
            assert name == "collection_consume_research_request_v1"
            assert (args["p_registration"], args["p_batch"], args["p_scenario"], args["p_model"]) == (
                None, block.spec.batch_id, ev.scenario_for(domain), block.pack["model"])


def test_vault_gate_refuses_wrong_tool_wrong_hash_and_model_responses(block, vault):
    requests = ev.frozen_requests("acme.com", catalog())
    refused = [
        tool_document(ev.TOOLS["news"], ev.request_hash(requests["info"])),  # an approved hash under another tool
        tool_document(ev.TOOLS["info"], ev.request_hash({**requests["info"], "payload": {"domain": "acme.com"}})),
        tool_document("exa_search", ev.request_hash(requests["info"])),
    ]
    for document in refused:
        with pytest.raises(ValueError, match="outside approved grant"):
            consume(document)
    model_turn = {**tool_document("x", "y"), "research_responses": True}
    del model_turn["tool"], model_turn["parameters_hash"]
    with pytest.raises(ValueError, match="outside approved grant"):
        consume(model_turn)


def test_vault_gate_keeps_the_original_research_grant_unchanged(tmp_path, vault, monkeypatch):
    params = {"tool": "exa_search", "payload": {"query": "acme"}}
    doc = {"schema": "collection.research-grant.v1", "approvals": {k: "sha256:" + "a" * 64 for k in
           ("delegated_funding", "provider_zero_retention", "source_reuse", "personal_data")},
           "batch_id": "pool-" + "b" * 64, "registration_id": None, "miner_hotkey": None, "owner_coldkey": None,
           "payer_selection": "signed-provider-grants-v1", "terms_sha256": "sha256:" + "c" * 64,
           "scenario_id": "research-acme", "icp_sha256": "sha256:" + "d" * 64,
           "model": "deepseek/deepseek-v4.1-flash-1017", "expires_at": int(time.time()) + 600,
           "hosts": ["acme.com"], "deepline_requests": [contracts.document_hash(params)]}
    path = tmp_path / "grant.json"
    path.write_text(json.dumps(doc))
    path.chmod(0o600)
    monkeypatch.setenv("LAB_ARENA_COLLECTION_RESEARCH_GRANT_FILE", str(path))
    monkeypatch.setenv("LAB_ARENA_COLLECTION_RESEARCH_GRANT_SHA256", contracts.document_hash(doc))
    assert isinstance(ev.deployed_grant(), ResearchGrant)
    ((_, args),) = consume(tool_document("exa_search", contracts.document_hash(params)))
    assert (args["p_registration"], args["p_batch"], args["p_scenario"]) == (None, doc["batch_id"], "research-acme")
    with pytest.raises(ValueError, match="outside approved grant"):
        consume(tool_document(ev.TOOLS["info"], contracts.document_hash(params)))


# --- runner ----------------------------------------------------------------------------------


class Objects:
    def __init__(self):
        self.data = {}

    def put(self, key, value):
        self.data[key] = bytes(value)

    def get_bounded(self, key, limit):
        value = self.data[key]
        assert len(value) <= limit
        return value


PDL_BODY = {"status": 200, "name": "Acme", "website": "acme.com", "employee_count": 120}
REPLIES = {"info": (PDL_BODY, 100_000), "news": ({"data": [{"id": "n1", "type": "news_event"}]}, 56_000),
           "jobs": ({"data": [{"id": "j1", "title": "Platform Engineer"}]}, 56_000),
           "tech": ({"data": [{"id": "t1", "type": "technology_detection"}]}, 56_000)}


class Broker:
    def __init__(self, replies=REPLIES):
        self.replies, self.sent, self.catalog = dict(replies), [], None

    def deepline(self, request_id, params, *, with_cost=False):
        assert with_cost and self.catalog is not None
        self.sent.append((request_id, params))
        reply = self.replies[request_id.removeprefix("evidence-")]
        if isinstance(reply, Exception):
            raise reply
        return reply


def job_for(block, domain="acme.com", **changes):
    return {"job_id": "00000000-0000-4000-8000-0000000000aa", "batch_id": block.spec.batch_id,
            "scenario_id": ev.scenario_for(domain), "model": block.pack["model"], "mode": "live",
            "task_scope": "live_gtm_research", "terms_sha256": block.pack["terms_sha256"],
            "harness_commit": ev.EVIDENCE_LOOKUP_REV, "deepline_key_id": "key-1",
            "deepline_funder": {"registration_id": "r", "miner_hotkey": "h", "owner_coldkey": "c"},
            "reward_rate_bps": RESEARCH_BATCH_RATE[block.pack["terms_sha256"]], "lease_token": "lease",
            "miner_hotkey": "m", "owner_coldkey": "c", **changes}


def run(block, broker, job=None):
    objects = Objects()
    lookup = ev.EvidenceLookup(ev.EvidenceCases(block.index), grant=block.grant, objects=objects)
    return lookup(job or job_for(block), broker), objects


def journal_index(objects, job):
    return json.loads(objects.data[f"collection/{job['batch_id']}/{job['job_id']}/research-events/index.json"])


def test_runner_calls_the_four_fixed_requests_in_order_and_journals_everything(block):
    broker = Broker()
    evidence, objects = run(block, broker)
    assert [r for r, _ in broker.sent] == ["evidence-info", "evidence-news", "evidence-jobs", "evidence-tech"]
    assert [p for _, p in broker.sent] == list(ev.frozen_requests("acme.com", catalog()).values())
    assert ev.accepted(evidence) and evidence["checks"] == dict.fromkeys(
        ("complete_plan", "receipts", "privacy", "catalog_match"), True)
    assert {s: p["status"] for s, p in evidence["parts"].items()} == dict.fromkeys(ev.STEPS, "ok")
    assert evidence["parts"]["info"]["result"] == PDL_BODY and evidence["parts"]["tech"]["actual_microusd"] == 56_000
    index = journal_index(objects, job_for(block))
    assert index["status"] == "completed" and index["complete"] and len(index["event_hashes"]) == 9
    kinds = [json.loads(objects.data[k])["authority"] for k in sorted(objects.data) if "/research-events/0" in k]
    assert kinds == ["gateway_input"] + ["gateway_request", "gateway_result"] * 4


def test_a_verified_people_data_labs_miss_is_a_terminal_answer(block):
    evidence, _ = run(block, Broker({**REPLIES, "info": ({"data": None}, 0)}))
    assert ev.accepted(evidence)
    assert evidence["parts"]["info"]["status"] == "miss" and evidence["parts"]["info"]["actual_microusd"] == 0


@pytest.mark.parametrize("reply,error", [
    # A non-200 reply, including a provider "no result" status, is never guessed to be a miss.
    (CollectionCallError("provider reply unavailable or unverified"), "provider_unverified"),
    (ReservationExceedsBudget("budget"), "budget_exhausted"),
    ((PDL_BODY, None), "cost_unverified"),
])
def test_provider_error_or_uncertain_cost_leaves_the_job_incomplete_without_further_spend(block, reply, error):
    broker = Broker({**REPLIES, "info": reply})
    evidence, objects = run(block, broker)
    assert len(broker.sent) == 1 and not ev.accepted(evidence)
    assert evidence["parts"]["info"]["status"] == "error" and evidence["parts"]["info"]["error"] == error
    assert list(evidence["parts"]) == ["info"] and evidence["checks"]["complete_plan"] is False
    index = journal_index(objects, job_for(block))
    assert index["status"] == "completed" and index["complete"] is False


def test_interruption_saves_the_journal_and_recovery_pointer(block):
    broker = Broker({**REPLIES, "news": RuntimeError("worker stopped")})
    objects = Objects()
    lookup = ev.EvidenceLookup(ev.EvidenceCases(block.index), grant=block.grant, objects=objects)
    job = job_for(block)
    with pytest.raises(RuntimeError):
        lookup(job, broker)
    index = journal_index(objects, job)
    assert index["status"] == "interrupted" and index["cause"] == "RuntimeError" and len(index["event_hashes"]) == 4
    pointer = json.loads(objects.data[f"collection/{job['batch_id']}/{job['job_id']}/saved/research-interruption.json"])
    saved = json.loads(objects.data[pointer["key"]])
    assert [c["response"] for c in saved["provider_calls"]] == [PDL_BODY]


def test_runner_refuses_other_harness_scenario_or_unfunded_jobs(block):
    for job in (job_for(block, harness_commit="1" * 40), job_for(block, scenario_id="research-evidence-" + "0" * 16),
                job_for(block, deepline_funder=None)):
        with pytest.raises((ValueError, KeyError)):
            run(block, Broker(), job)


# --- compiler --------------------------------------------------------------------------------


@pytest.mark.parametrize("domains", [
    ["acme.com/about"], ["sales@acme.com"], ["https://acme.com"], ["acme.com", "acme.com"], ["Acme.com"],
    ["10.0.0.1"], ["localhost"], ["intranet.local"], ["acme"], [], "acme.com",
])
def test_compiler_refuses_anything_but_distinct_public_domains(tmp_path, domains):
    with pytest.raises(ValueError):
        compiler.compile_evidence_block(domains=domains, catalog=catalog(), prompt=PROMPT, approvals=APPROVALS,
                                        expires_at=int(time.time()) + 3600, output_dir=tmp_path / "x")
    assert not (tmp_path / "x").exists()


def test_compiler_refuses_a_budget_below_the_reserved_plan(tmp_path):
    with pytest.raises(ValueError, match="exceeds the job budget"):
        compiler.compile_evidence_block(domains=["acme.com"], catalog=catalog(), prompt=PROMPT, approvals=APPROVALS,
                                        expires_at=int(time.time()) + 3600, output_dir=tmp_path, budget_microusd=200_000)


# --- governed run and export -----------------------------------------------------------------


def intake(block, job):
    def claim(spec, harness_commit, *, expected_model="*"):
        assert spec is block.spec and harness_commit == ev.EVIDENCE_LOOKUP_REV
        return dict(job, deepline_funder=None)
    return SimpleNamespace(claim_research_pool=claim)


def test_governed_run_and_export_shape(block, tmp_path, monkeypatch):
    job = job_for(block)
    funder = {"registration_id": "r", "miner_hotkey": "h", "owner_coldkey": "c", "settled_microusd": 268_000,
              "consent": {"body": {"task_scope": "live_gtm_research"}}}
    auth = {job["job_id"]: {"miner_cost_microusd": 268_000, "deepline_funder": funder}}
    finished = []
    monkeypatch.setattr(ev, "verified_grants", lambda *a, **k: auth)
    monkeypatch.setattr(ev, "CollectionBroker", lambda *a, **k: Broker())
    monkeypatch.setattr(ev, "finish_pool_job", lambda intake, db, j, status, quality, artifact, epoch:
                        finished.append((status, quality, artifact)))
    objects = Objects()
    lookup = ev.EvidenceLookup(ev.EvidenceCases(block.index), grant=block.grant, objects=objects)
    owners = lambda hk: SimpleNamespace(coldkey="c")
    assert ev.run_evidence_pack(block.spec, lookup, intake(block, job), None, objects, None, None, owners, None) == 1
    ((status, quality, artifact),) = finished
    assert status == "accepted" and quality == {"payment_rule": "verified_actual_cost_v1", "training_status": "accepted"}

    accepted = dict(job, status="accepted", artifact_sha256=artifact, price_microusd=pool_target_microusd(job, 268_000))
    database = SimpleNamespace(rpc=lambda name, params: [accepted, dict(job, job_id="other", status="failed")])
    output = tmp_path / "evidence.zip"
    metadata = ev.export_evidence_pack(block.spec, database, objects, output)
    assert metadata["records"] == 1 and metadata["pack_version"] == "poet-evidence-pack-v1"
    with ZipFile(output) as z:
        assert sorted(z.namelist()) == ["metadata.json", "provenance.json", "records.jsonl"]
        (record,) = [json.loads(line) for line in z.read("records.jsonl").decode().splitlines()]
        provenance = json.loads(z.read("provenance.json"))
    assert set(record) == {"pack_version", "domain", "company_name", "fetched_at", *ev.STEPS}
    assert record["domain"] == "acme.com" and record["company_name"] is None
    assert record["info"] == {"status": "ok", "error": None, "result": PDL_BODY, "cost_microusd": 100_000,
                              "parameters_hash": ev.request_hash(ev.frozen_requests("acme.com", catalog())["info"]),
                              "response_sha256": contracts.document_hash(PDL_BODY)}
    assert provenance[0]["cost_microusd"] == 268_000 and len(provenance[0]["event_hashes"]) == 9


def test_incomplete_run_is_unpaid_and_never_exported(block, tmp_path, monkeypatch):
    job = job_for(block)
    funder = {"registration_id": "r", "miner_hotkey": "h", "owner_coldkey": "c", "consent": {"body": {}}}
    finished = []
    monkeypatch.setattr(ev, "verified_grants", lambda *a, **k: {job["job_id"]: {"deepline_funder": funder}})
    monkeypatch.setattr(ev, "CollectionBroker", lambda *a, **k: Broker({**REPLIES, "jobs": CollectionCallError("x")}))
    monkeypatch.setattr(ev, "finish_pool_job", lambda intake, db, j, status, quality, artifact, epoch:
                        finished.append((status, quality)))
    lookup = ev.EvidenceLookup(ev.EvidenceCases(block.index), grant=block.grant, objects=Objects())
    ev.run_evidence_pack(block.spec, lookup, intake(block, job), None, lookup.objects, None, None,
                         lambda hk: SimpleNamespace(coldkey="c"), None)
    assert finished == [("failed", {"training_status": "incomplete", "completion_reason": "evidence_lookup_incomplete"})]
    with pytest.raises(ValueError, match="no accepted"):
        ev.export_evidence_pack(block.spec, SimpleNamespace(rpc=lambda *a: [dict(job, status="failed")]),
                                lookup.objects, tmp_path / "none.zip")


def test_locked_worker_preflight_dispatches_evidence_packs_without_model_sources(block, tmp_path, capsys):
    from scripts import run_locked_collection

    prompt = tmp_path / "prompt.json"
    prompt.write_text(json.dumps(PROMPT))
    assert run_locked_collection.main([
        "--batch", str(block.out / "packs" / f"{block.spec.batch_id}.json"), "--prompt", str(prompt),
        "--research-case-index", str(block.out / "index.json"), "--preflight",
    ]) in (0, None)
    report = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert report == {"batch": block.spec.batch_id, "models": 1, "scenarios": 2,
                      "champion": ev.EVIDENCE_LOOKUP_REV, "builder": ev.EVIDENCE_LOOKUP_REV}
