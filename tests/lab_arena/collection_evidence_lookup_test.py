"""Company evidence lookups without any network: grant, vault gate, runner, compiler and export."""

from __future__ import annotations

import base64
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


NOT_FOUND_RAW = b'{"status":404,"error":{"type":"not_found"}}'
PDL_BODY = {"status": 200, "name": "Acme", "website": "acme.com", "employee_count": 120}
REPLIES = {"info": (PDL_BODY, 100_000), "news": ({"data": [{"id": "n1", "type": "news_event"}]}, 56_000),
           "jobs": ({"data": [{"id": "j1", "title": "Platform Engineer"}]}, 56_000),
           "tech": ({"data": [{"id": "t1", "type": "technology_detection"}]}, 56_000)}


class Broker:
    def __init__(self, replies=REPLIES):
        self.replies, self.sent, self.catalog, self.raw_response_sink = dict(replies), [], None, None

    def deepline(self, request_id, params, *, with_cost=False):
        """Like CollectionBroker: the raw reply reaches the private sink before billing and validation."""
        assert with_cost and self.catalog is not None
        self.sent.append((request_id, params))
        reply = self.replies[request_id.removeprefix("evidence-")]
        if isinstance(reply, (ev.RawCaptureError, ReservationExceedsBudget)):
            raise reply
        if isinstance(reply, CollectionCallError):
            self.raw_response_sink(request_id, 404, NOT_FOUND_RAW)
            raise reply
        if isinstance(reply, BaseException):
            raise reply
        self.raw_response_sink(request_id, 200, json.dumps(reply[0]).encode())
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


def raw_reply(objects, sha256):
    (key,) = [k for k in objects.data if k.endswith(sha256.removeprefix("sha256:") + ".json") and "/evidence-raw-" in k]
    return json.loads(objects.data[key])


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
    assert evidence["parts"]["info"] == {"status": "ok", "error": None, "result": PDL_BODY}
    assert evidence["provenance"]["tech"]["cost_microusd"] == 56_000 and "truncated" not in evidence["provenance"]["news"]
    assert ev.company_name(evidence) == "Acme"
    index = journal_index(objects, job_for(block))
    assert index["status"] == "completed" and index["complete"] and len(index["event_hashes"]) == 9
    kinds = [json.loads(objects.data[k])["authority"] for k in sorted(objects.data) if "/research-events/0" in k]
    assert kinds == ["gateway_input"] + ["gateway_request", "gateway_result"] * 4


def test_a_verified_people_data_labs_miss_is_a_terminal_answer(block):
    evidence, _ = run(block, Broker({**REPLIES, "info": ({"data": None}, 0)}))
    assert ev.accepted(evidence)
    assert evidence["parts"]["info"]["status"] == "miss" and evidence["provenance"]["info"]["cost_microusd"] == 0
    assert ev.company_name(evidence) is None


@pytest.mark.parametrize("reply,error", [
    # A non-200 reply, including a provider "no result" status, is never guessed to be a miss.
    (CollectionCallError("provider reply unavailable or unverified"), "provider_unverified"),
    (ReservationExceedsBudget("budget"), "budget_exhausted"),
    (ev.RawCaptureError("private capture failed"), "raw_capture_failed"),
    ((PDL_BODY, None), "cost_unverified"),
])
def test_provider_error_or_uncertain_cost_leaves_the_job_incomplete_without_further_spend(block, reply, error):
    broker = Broker({**REPLIES, "info": reply})
    evidence, objects = run(block, broker)
    assert len(broker.sent) == 1 and not ev.accepted(evidence)
    assert evidence["parts"]["info"]["status"] == "error" and evidence["parts"]["info"]["error"] == error
    assert list(evidence["parts"]) == ["info"] and evidence["checks"]["complete_plan"] is False
    assert evidence["parts"]["info"]["result"] is None
    if error in ("budget_exhausted", "raw_capture_failed"):
        assert evidence["provenance"]["info"]["raw_sha256"] is None
    else:
        raw = raw_reply(objects, evidence["provenance"]["info"]["raw_sha256"])
        assert raw["http_status"] in (200, 404) and raw["body_b64"]
    index = journal_index(objects, job_for(block))
    assert index["status"] == "completed" and index["complete"] is False


def test_replies_remain_recoverable_when_the_journal_cannot_be_sealed(block):
    class FailedIndex(Objects):
        def put(self, key, value):
            if key.endswith("/research-events/index.json"):
                raise OSError("journal seal failed")
            super().put(key, value)

    objects, job = FailedIndex(), job_for(block)
    lookup = ev.EvidenceLookup(ev.EvidenceCases(block.index), grant=block.grant, objects=objects)
    with pytest.raises(OSError, match="journal seal failed"):
        lookup(job, Broker())
    pointer = json.loads(objects.data[f"collection/{job['batch_id']}/{job['job_id']}/saved/research-interruption.json"])
    saved = json.loads(objects.data[pointer["key"]])
    assert saved["cause"] == "OSError" and not saved["complete"]
    assert [entry["step"] for entry in saved["raw_responses"]] == list(ev.STEPS)
    for step in ev.STEPS:
        key = f"collection/{job['batch_id']}/{job['job_id']}/saved/evidence-raw-{step}.json"
        pointer = json.loads(objects.data[key])
        raw = ev.read_artifact(objects, job["batch_id"], job["job_id"], "evidence-raw-" + step, pointer, 1 << 20)
        assert json.loads(base64.b64decode(raw["body_b64"])) == REPLIES[step][0]


@pytest.mark.parametrize("stop", [RuntimeError, KeyboardInterrupt, SystemExit])
def test_interruption_saves_the_journal_and_recovery_pointer(block, stop):
    broker = Broker({**REPLIES, "news": stop("worker stopped")})
    objects = Objects()
    lookup = ev.EvidenceLookup(ev.EvidenceCases(block.index), grant=block.grant, objects=objects)
    job = job_for(block)
    with pytest.raises(stop, match="worker stopped"):
        lookup(job, broker)
    index = journal_index(objects, job)
    assert index["status"] == "interrupted" and index["cause"] == stop.__name__ and len(index["event_hashes"]) == 4
    pointer = json.loads(objects.data[f"collection/{job['batch_id']}/{job['job_id']}/saved/research-interruption.json"])
    saved = json.loads(objects.data[pointer["key"]])
    assert [c["response"] for c in saved["provider_calls"]] == [PDL_BODY]
    assert len(broker.sent) == 2 and [r["step"] for r in saved["raw_responses"]] == ["info"]


@pytest.mark.parametrize("failed_key", ["saved/evidence-raw-info.json", "research-events/index.json"])
def test_lookup_recovers_a_verified_reply_after_lost_write_ack(block, failed_key):
    class LostAck(Objects):
        def put(self, key, value):
            assert key not in self.data, "must not replace a possibly committed index"
            super().put(key, value)
            if key.endswith(failed_key):
                raise KeyboardInterrupt

    objects, job, broker = LostAck(), job_for(block), Broker()
    with pytest.raises(KeyboardInterrupt):
        ev.EvidenceLookup(ev.EvidenceCases(block.index), grant=block.grant, objects=objects)(job, broker)
    root = f"collection/{job['batch_id']}/{job['job_id']}"
    ptr = json.loads(objects.data[f"{root}/saved/research-interruption.json"])
    doc = ev.read_artifact(objects, job["batch_id"], job["job_id"], "research-interruption", ptr, 1 << 20)
    assert not doc["complete"] and doc["cause"] == "KeyboardInterrupt"
    assert len(doc["raw_responses"]) == len(broker.sent)
    assert raw_reply(objects, doc["raw_responses"][0]["sha256"])["http_status"] == 200
    if failed_key.startswith("saved/"):
        assert len(broker.sent) == 1 and journal_index(objects, job)["status"] == "interrupted"
    else:
        assert len(broker.sent) == 4 and journal_index(objects, job)["status"] == "completed"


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


def test_compiler_reuses_validated_catalog_without_sharing_mutable_cases(tmp_path, monkeypatch):
    snapshot = catalog()
    encode = deepline_catalog._encoded
    encoded = []

    def count_catalog(value):
        if isinstance(value, dict) and "catalog_hash" in value and "tools" in value:
            encoded.append(value["catalog_hash"])
        return encode(value)

    monkeypatch.setattr(deepline_catalog, "_encoded", count_catalog)
    compiler.compile_evidence_block(domains=DOMAINS, catalog=snapshot, prompt=PROMPT, approvals=APPROVALS,
                                    expires_at=int(time.time()) + 3600, output_dir=tmp_path)
    # Only the compiler needs a copy. Worker preflight validates each case once.
    assert len(encoded) <= 2 + len(DOMAINS)
    index = json.loads((tmp_path / "index.json").read_text())
    cases = ev.EvidenceCases(index)
    assert json.loads(json.dumps(cases.index)) == index
    first, second = (ev.scenario_for(domain) for domain in DOMAINS)
    index[second]["deepline_catalog"]["tools"][0]["provider"] = "changed"
    assert cases.index[second]["deepline_catalog"] == snapshot
    cases.index[first]["deepline_catalog"]["tools"].clear()
    assert cases.index[second]["deepline_catalog"] == snapshot
    with pytest.raises(deepline_catalog.CatalogError):
        ev.EvidenceCases(index)  # Same claimed hash, different bytes in the second case.
    with pytest.raises(deepline_catalog.CatalogError):
        ev.EvidenceCases.validate_index(index)


def test_compiler_finishes_worker_checks_before_writing(tmp_path, monkeypatch):
    requests = ev.frozen_requests
    seen = []

    def reject_last_worker_check(domain, catalog):
        seen.append(domain)
        if domain == DOMAINS[-1] and seen.count(domain) == 2:
            raise ValueError("last case refused")
        return requests(domain, catalog)

    monkeypatch.setattr(ev, "frozen_requests", reject_last_worker_check)
    with pytest.raises(ValueError, match="last case refused"):
        compiler.compile_evidence_block(domains=DOMAINS, catalog=catalog(), prompt=PROMPT, approvals=APPROVALS,
                                        expires_at=int(time.time()) + 3600, output_dir=tmp_path)
    assert seen == DOMAINS + DOMAINS
    assert not list(tmp_path.iterdir())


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
    assert set(record) == {"pack_version", "domain", "company_name", "fetched_at", "provenance", *ev.STEPS}
    assert record["domain"] == "acme.com" and record["company_name"] == "Acme"
    assert all(set(record[step]) == {"status", "error", "result"} for step in ev.STEPS)
    assert record["info"] == {"status": "ok", "error": None, "result": PDL_BODY}
    info = record["provenance"]["info"]
    assert {k: info[k] for k in ("cost_microusd", "parameters_hash", "response_sha256")} == {
        "cost_microusd": 100_000, "parameters_hash": ev.request_hash(ev.frozen_requests("acme.com", catalog())["info"]),
        "response_sha256": contracts.document_hash(PDL_BODY)}
    assert info["raw_sha256"].startswith("sha256:")
    assert provenance[0]["cost_microusd"] == 268_000 and len(provenance[0]["event_hashes"]) == 9

    key, = [k for k in objects.data if k.endswith("evidence-raw-info-" + info["raw_sha256"][7:] + ".json")]
    objects.data[key] = b"{}"
    retry = tmp_path / "corrupt.zip"
    with pytest.raises(ValueError, match="stored evidence"):
        ev.export_evidence_pack(block.spec, database, objects, retry)
    assert not retry.exists()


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
    assert finished == [("failed", {"training_status": "incomplete", "completion_reason": "research_evidence_unverified"})]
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


# --- review fixes: lossless capture, inner statuses, truncation, zero cost, narrow vault import --


def test_a_credential_shaped_reply_is_kept_raw_but_never_trained_on_or_exported(block, tmp_path, monkeypatch):
    leaked = {"data": [{"id": "n1", "note": "password: hunter22", "url": "https://x.example/?api_key=abcdef123456"}]}
    broker = Broker({**REPLIES, "news": (leaked, 56_000)})
    evidence, objects = run(block, broker)
    assert len(broker.sent) == 2 and not ev.accepted(evidence) and evidence["checks"]["privacy"] is False
    assert evidence["parts"]["news"] == {"status": "error", "error": "privacy_refused", "result": None}
    # The paid reply is persisted byte for byte in the private store before the privacy check.
    raw = raw_reply(objects, evidence["provenance"]["news"]["raw_sha256"])
    assert json.loads(base64.b64decode(raw["body_b64"])) == leaked and raw["http_status"] == 200
    assert evidence["provenance"]["news"]["cost_microusd"] == 56_000
    journal = b"".join(v for k, v in objects.data.items() if "/research-events/" in k)
    assert b"hunter22" not in journal and b"abcdef123456" not in journal

    job = job_for(block)
    funder = {"registration_id": "r", "miner_hotkey": "h", "owner_coldkey": "c", "consent": {"body": {}}}
    finished = []
    monkeypatch.setattr(ev, "verified_grants", lambda *a, **k: {job["job_id"]: {"deepline_funder": funder}})
    monkeypatch.setattr(ev, "CollectionBroker", lambda *a, **k: Broker({**REPLIES, "news": (leaked, 56_000)}))
    monkeypatch.setattr(ev, "finish_pool_job", lambda intake_, db, j, status, quality, artifact, epoch:
                        finished.append((status, quality)))
    lookup = ev.EvidenceLookup(ev.EvidenceCases(block.index), grant=block.grant, objects=Objects())
    ev.run_evidence_pack(block.spec, lookup, intake(block, job), None, lookup.objects, None, None,
                         lambda hk: SimpleNamespace(coldkey="c"), None)
    assert finished == [("failed", {"training_status": "incomplete", "completion_reason": "research_evidence_unverified"})]
    with pytest.raises(ValueError, match="no accepted"):
        ev.export_evidence_pack(block.spec, SimpleNamespace(rpc=lambda *a: [dict(job, status="failed")]),
                                lookup.objects, tmp_path / "none.zip")


def test_interruption_record_references_every_raw_reply(block):
    broker = Broker({**REPLIES, "jobs": RuntimeError("worker stopped")})
    objects = Objects()
    job = job_for(block)
    with pytest.raises(RuntimeError):
        ev.EvidenceLookup(ev.EvidenceCases(block.index), grant=block.grant, objects=objects)(job, broker)
    pointer = json.loads(objects.data[f"collection/{job['batch_id']}/{job['job_id']}/saved/research-interruption.json"])
    saved = json.loads(objects.data[pointer["key"]])
    assert [r["step"] for r in saved["raw_responses"]] == ["info", "news"]
    assert all(raw_reply(objects, r["sha256"])["http_status"] == 200 for r in saved["raw_responses"])


@pytest.mark.parametrize("body,status,error", [
    ({"status": 404, "error": {"type": "not_found"}}, "miss", None),
    ({"status": "completed", "result": {"status": 404, "error": {"type": "not_found", "message": "No match"}}}, "miss", None),
    ({"status": "completed", "result": {"error": {"type": "not_found"}}}, "miss", None),
    ({"status": 500, "error": {"type": "server_error"}}, "error", "provider_inner_status"),
    ({"status": "completed", "result": {"status": "402"}}, "error", "provider_inner_status"),
    ({"status": "completed", "result": {"status": 200, "name": "Acme"}}, "ok", None),
])
def test_inner_provider_status_inside_a_200_reply(block, body, status, error):
    """UNVERIFIED shapes: these inner People Data Labs statuses are assumed, not recorded from Deepline.

    A five-domain shadow run will record real fixtures. An inner not-found is a terminal miss;
    any other inner non-200 status leaves the job incomplete and unpaid.
    """
    evidence, _ = run(block, Broker({**REPLIES, "info": (body, 0 if status == "miss" else 100_000)}))
    assert (evidence["parts"]["info"]["status"], evidence["parts"]["info"]["error"]) == (status, error)
    assert ev.accepted(evidence) is (error is None)


@pytest.mark.parametrize("reply", [
    {"status": "failed", "result": {"data": None}},
    {"status": "queued", "result": {"data": []}},
    {"status": "completed", "result": {"status": "cancelled", "data": None}},
    {"status": "completed", "result": {"data": None, "meta": {"status": 429}}},
    {"status": "completed", "result": {"error": {"type": "server_error"}}},
    {"status": "completed", "result": {"status": 500, "error": {"type": "not_found"}}},
    {"status": "no_result", "result": {"data": [{"id": "conflict"}]}},
    {"status": "completed", "result": {"data": [], "meta": {"message_type": "error"}}},
    {"status": "completed", "result": {"data": [], "errors": [{"message": "try again"}]}},
    {"status": "completed", "result": {"data": [{"error": "bad request"}]}},
    {"status": "no_result", "result": {"data": False}},
    {"status": "completed", "meta": {"resultFound": False}},
    {"status": "completed", "billing": {"pricing_status": "final"}},
    {},
])
def test_settled_provider_failure_is_not_company_evidence(block, reply):
    broker = Broker({**REPLIES, "news": (reply, 56_000)})
    evidence, objects = run(block, broker)
    assert len(broker.sent) == 2 and not ev.accepted(evidence)
    assert evidence["parts"]["news"] == {"status": "error", "error": "provider_inner_status", "result": None}
    proof = evidence["provenance"]["news"]
    assert proof["cost_microusd"] == 56_000
    assert json.loads(base64.b64decode(raw_reply(objects, proof["raw_sha256"])["body_b64"])) == reply


@pytest.mark.parametrize("contact", [None, {}, [], {"name": "Private fixture"}])
def test_job_openings_keep_recruiter_details_only_in_private_capture(block, contact):
    body = {"status": "completed", "result": {"data": [{"attributes": {"recruiter_data": contact}}]}}
    broker = Broker({**REPLIES, "jobs": (body, 56_000)})
    evidence, objects = run(block, broker)
    assert ev.accepted(evidence) is (not contact)
    if contact:
        assert len(broker.sent) == 3 and evidence["checks"]["privacy"] is False
        assert evidence["parts"]["jobs"]["error"] == "privacy_refused"
        raw = raw_reply(objects, evidence["provenance"]["jobs"]["raw_sha256"])
        assert json.loads(base64.b64decode(raw["body_b64"])) == body
        assert all(b"Private fixture" not in v for k, v in objects.data.items() if "/research-events/" in k)


@pytest.mark.parametrize("step, data", [("info", []), ("info", {}), ("news", {}), ("news", None)])
def test_wrong_payload_type_is_not_a_verified_miss(block, step, data):
    broker = Broker({**REPLIES, step: ({"status": 200, "data": data}, 0)})
    evidence, _ = run(block, broker)
    assert evidence["parts"][step]["error"] == "provider_inner_status"
    assert not ev.accepted(evidence)


def test_empty_feed_and_row_status_are_valid(block):
    broker = Broker({**REPLIES, "news": ({"status": "completed", "result": {"data": []}}, 0),
                     "jobs": ({"data": [{"id": "one", "status": "open"}]}, 56_000)})
    evidence, _ = run(block, broker)
    assert ev.accepted(evidence)
    assert evidence["parts"]["news"]["status"] == "miss"


def test_accepted_requires_complete_originals_and_explicit_checks(block):
    evidence, _ = run(block, Broker())
    assert ev.accepted(evidence)
    assert not ev.accepted(dict(evidence, schema="other"))
    assert not ev.accepted(dict(evidence, checks={}))
    assert not ev.accepted(dict(evidence, event_hashes=[]))
    assert not ev.accepted(dict(evidence, parts={}))
    evidence["provenance"]["jobs"]["raw_sha256"] = None
    assert not ev.accepted(evidence)


def test_a_full_page_is_flagged_as_truncated(block):
    page = {"data": [{"id": f"j{i}"} for i in range(100)]}
    evidence, _ = run(block, Broker({**REPLIES, "jobs": (page, 56_000), "tech": ({"data": [{"id": "t"}] * 99}, 56_000)}))
    assert evidence["provenance"]["jobs"]["truncated"] is True and "truncated" not in evidence["provenance"]["tech"]
    assert ev.accepted(evidence)


def _governed(block, monkeypatch, replies, finish):
    job = job_for(block)
    funder = {"registration_id": "r", "miner_hotkey": "h", "owner_coldkey": "c", "consent": {"body": {}}}
    monkeypatch.setattr(ev, "verified_grants", lambda *a, **k: {job["job_id"]: {"deepline_funder": funder}})
    monkeypatch.setattr(ev, "CollectionBroker", lambda *a, **k: Broker(replies))
    monkeypatch.setattr(ev, "finish_pool_job", finish)
    lookup = ev.EvidenceLookup(ev.EvidenceCases(block.index), grant=block.grant, objects=Objects())
    return ev.run_evidence_pack(block.spec, lookup, intake(block, job), None, lookup.objects, None, None,
                                lambda hk: SimpleNamespace(coldkey="c"), None)


def test_a_zero_cost_plan_is_closed_unpaid(block, monkeypatch):
    finished = []
    zero = {step: (body, 0) for step, (body, _) in REPLIES.items()}
    _governed(block, monkeypatch, zero, lambda i, d, j, status, quality, a, e: finished.append((status, quality)))
    assert finished == [("failed", {"training_status": "incomplete", "completion_reason": "research_evidence_unverified"})]


def test_a_funding_guard_refusal_closes_the_job_instead_of_leaving_it_leased(block, monkeypatch):
    finished = []

    def finish(i, d, j, status, quality, a, e):
        finished.append((status, quality))
        if status == "accepted":
            raise RuntimeError("P0001: missing verified collection funding")

    assert _governed(block, monkeypatch, REPLIES, finish) == 1
    assert [s for s, _ in finished] == ["accepted", "failed"]
    assert finished[1][1] == {"training_status": "incomplete", "completion_reason": "research_evidence_unverified"}


def test_ordinary_research_vault_requests_never_import_the_evidence_module(tmp_path, vault, monkeypatch):
    import sys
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
    monkeypatch.setitem(sys.modules, "lab_arena.collection_evidence_grant", None)  # any import of it now fails
    ((_, args),) = consume(tool_document("exa_search", contracts.document_hash(params)))
    assert args["p_scenario"] == "research-acme"
