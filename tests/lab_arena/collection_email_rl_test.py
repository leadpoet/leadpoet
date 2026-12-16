from hashlib import sha256
import json
from pathlib import Path
import re
from types import SimpleNamespace
from unittest.mock import Mock
from urllib.parse import urlsplit

import pytest

from lab_arena import broker, collection_email_rl as email_rl, collection_vault as gateway, ranked_campaign
from lead_order_vault import envelope
from lead_order_vault.vault import EVALUATION_NAMESPACE, EVALUATION_PURPOSE, Vault, VaultError

MIGRATION = Path(__file__).resolve().parents[2] / "scripts" / "911-email-rl-evaluation-rosters.sql"
MIGRATION_923 = MIGRATION.with_name("923-email-rl-reasoning-off-rosters.sql")
MIGRATION_928 = MIGRATION.with_name("928-email-rl-mistral-low-roster.sql")
REASONING_OFF_CELLS = ("kimi_off", "mistral_off")
# Cells registered after 911: the gateway reaches them only through consume v1.
LATER_CELLS = REASONING_OFF_CELLS + ("mistral_low",)


def migration_for(cell):
    if cell == "mistral_low":
        return MIGRATION_928
    return MIGRATION_923 if cell in REASONING_OFF_CELLS else MIGRATION


BATCHES = {
    "mini": "pool-05fada4d3bb1c354c2da553c52fbecd9934ef6dc89f8b07a0f599fb49e55b648",
    "kimi": "pool-7c66c7cfc67336663eb7595e9ed78bc7fa06423b1b76293692bdb21c038995d8",
    "mistral": "pool-e7594d5dae8e3b3bb106d9de79a4ee2ed9eb872ea3e9000b2168b2d781be0be8",
    "flash": "pool-2340ce2dc85676ef5b665576145191d9221e50657a4d8feed55425fe12d9ac8a",
    "luna": "pool-50646742adb42306a426d1dbc008bfe72f036f59b9c9e9a35cd5fca8a6070721",
    "sol": "pool-3b82e91511b113d6ff9db044f4884881830ea486571969be08ba820db07d7bb9",
    "kimi_off": "pool-3b1bbafe8b0d90bee5bf7e323625a9c3b7cb2fdeb26235108c06b7d7ae8fd00c",
    "mistral_off": "pool-2d4a19a7d50400d7d58122ff43cdbf25b5a25b937c1ead0b469c5a5769d6e877",
    "mistral_low": "pool-34538f54832d65a04277d974a200ad5bbc4997d93f58053e504ae93fd0a0d031",
}

SCOPES = {
    ("mini", True): "9837fec083ee95a07f12907c1a8e0f78b158bfd7b73c682a24664e65995f0678",
    ("mini", False): "52586a45489134665a285046aab668b81846e9e3c2b9bca39e8fdf12e0ec3d5d",
    ("kimi", True): "b531ced0dda5876ca513174f6476f238d9cd56bb96a23b0419b03934333217ed",
    ("kimi", False): "75aafa1ef6f0aa0dc61e4e11174b94b027cc7665662ecf53c512c622d1b2f52b",
    ("mistral", True): "10db0db10cf9c07c0c341e6438bba5710bc2553f07a955ed0f1add59da048df8",
    ("mistral", False): "33ac461a175cbd977d68ecddf5af87f1d140f99873f1bd011eed1ed85938f887",
    ("flash", True): "13e8c61325fc8df36b4966c1baa00cb1b08f4a59efe7aea33df3d107c6d4d47b",
    ("flash", False): "32bac156e48c84bdabeafd4419eaf975ec820e1cefebf0abcfb331500c4b0114",
    ("luna", True): "385f5b02c7d554c52e39fe582c4d3ea3832c4395fba9259a8d7923bfeaca8939",
    ("luna", False): "0f2ad605e49efa0446cd7051fa234d3c0e5448bbf897c8930d034e7dd434527b",
    ("sol", True): "29432fe170191253b97c149cde0bd87291edc95731c37a152dfdad472824dc90",
    ("sol", False): "58035b51acefe6e02707a53c6f2a46ebea1c17069bb634f86efa9002c85ec648",
    ("kimi_off", True): "9fabc4992d38556a31fd97b364bbbb482400472ffb8dc0ccbd124d56295f4d9f",
    ("kimi_off", False): "eb4c094ef3d0d848a42149243eb436d26949aa0d9c329b2fa7b3dda8389dcef9",
    ("mistral_off", True): "16c988bf456710eb4d3afe7a79cf660c59eca955354d1df2c53096510641c497",
    ("mistral_off", False): "f601dfe2213f6313d7d7282da94f7429315fc87798505caa20271504466b7a56",
    ("mistral_low", True): "da0a6b0e80322209a3cae0fd45f354b7f145214fe33137b10d67233f6155d5c4",
    ("mistral_low", False): "55e23913bd17532af1986d912c8d0cec15e3b8da2b879f5c651e0ebaa147e1c8",
}


@pytest.mark.parametrize("cell,canary", sorted(SCOPES))
def test_receipts_match_their_migration(tmp_path, capsys, cell, canary):
    from scripts.prepare_collection_experiment import main

    path = tmp_path / "scope.json"
    argv = ["email-rl", "plan", "--roster", cell, "--receipt", str(path)] + (["--canary"] if canary else [])
    assert main(argv) == 0
    plan = json.loads(capsys.readouterr().out)
    briefs = 600 if email_rl.CELLS[cell][0] == "anchors" else 200
    assert plan["batch"] == BATCHES[cell] == email_rl.batch_id(cell)
    assert plan["selected_slots"] == (2 if canary else briefs - 2)
    assert plan["selected_cap_microusd"] == plan["selected_slots"] * email_rl.CAP_MICROUSD
    assert sha256(path.read_bytes()).hexdigest() == plan["scope_sha256"] == SCOPES[cell, canary]
    sql = migration_for(cell).read_text()
    assert f"('{SCOPES[cell, canary]}',{plan['selected_slots']},{plan['selected_cap_microusd']}::bigint)" in sql


@pytest.mark.parametrize("path", [MIGRATION, MIGRATION_923, MIGRATION_928])
def test_migration_scenarios_and_batches_match_the_frozen_slots(path):
    sql = path.read_text()
    rows = re.findall(r"\(email_(\w+),\w+,'([^']+)',(\d+),(\d+),(\d+)\)", sql)
    assert {r[0] for r in rows} == {cell for cell in email_rl.CELLS if migration_for(cell) == path}
    for cell, route, base, briefs, canary in rows:
        base, briefs, canary = int(base), int(briefs), int(canary)
        assert f"email_{cell} constant text:='{BATCHES[cell]}'" in sql
        assert email_rl.routes(cell) == {email_rl.CELLS[cell][2]: route}
        formula = [f"ER-s{canary if s == 0 else base + s - 1 + (base + s - 1 >= canary)}" for s in range(briefs)]
        assert formula == [email_rl.scenario_for(b) for b in email_rl.slot_briefs(cell)]
        assert len(set(formula)) == briefs == len(email_rl.slot_hashes(cell))
        assert f"THEN {canary} ELSE {base}+slot-1+(CASE WHEN {base}+slot-1>={canary}" in sql
    assert sql.count("budget_microusd=50000") == len(rows)


def test_reasoning_off_cells_are_new_rosters_for_the_same_poet_cells():
    for cell, old in (("kimi_off", "kimi"), ("mistral_off", "mistral")):
        assert email_rl.poet_cell(cell) == email_rl.poet_cell(old)
        assert email_rl.CELLS[cell][:3] == email_rl.CELLS[old][:3] and email_rl.CELLS[cell][3]
        assert email_rl.max_tokens(cell) == email_rl.MAX_OUTPUT_TOKENS == 800 < email_rl.max_tokens(old)
        assert email_rl.slot_briefs(cell) == email_rl.slot_briefs(old)
        assert not set(email_rl.slot_hashes(cell)) & set(email_rl.slot_hashes(old))
        assert email_rl.batch_id(cell) != email_rl.batch_id(old)
        body = email_rl.request_for(cell, "Write to the fixture buyer.")
        assert body["reasoning"] == {"enabled": False} and body["max_tokens"] == 800
    index = email_rl.request_index()
    assert len(index) == sum(len(email_rl.slot_hashes(c)) for c in email_rl.CELLS)
    for cell in email_rl.CELLS:
        model = email_rl.CELLS[cell][2]
        assert {index[(model, h)][0] for h in email_rl.slot_hashes(cell)} == {cell}


def test_mistral_low_is_a_new_low_effort_roster_for_the_glm_cell():
    # Mistral rejects reasoning off for this model (error 3051), so the cell reasons at low effort.
    cell = "mistral_low"
    assert email_rl.CELLS[cell] == ("anchors", email_rl.GLM_53, ranked_campaign.MISTRAL_LARGE_4, "low")
    assert email_rl.poet_cell(cell) == email_rl.poet_cell("mistral") == email_rl.poet_cell("mistral_off")
    assert email_rl.slot_briefs(cell) == email_rl.slot_briefs("mistral")
    for old in ("mistral", "mistral_off"):
        assert not set(email_rl.slot_hashes(cell)) & set(email_rl.slot_hashes(old))
        assert email_rl.batch_id(cell) != email_rl.batch_id(old)
    body = email_rl.request_for(cell, "Write to the fixture buyer.")
    assert body["reasoning"] == {"effort": "low"}
    # The vault admits reasoning that is on only above a 1,024-token ceiling.
    assert body["max_tokens"] == email_rl.LOW_REASONING_MAX_TOKENS == 2048 > 1024
    assert email_rl.manifest(cell)["arms"][0]["reasoning_effort"] == "low"
    # The cells registered before 928 keep their exact settings, so their frozen hashes stand.
    assert [email_rl.manifest(c)["arms"][0]["reasoning_effort"] for c in ("mini", "kimi", "kimi_off")] == [
        "off", "default", "off"]


def test_closed_models_see_only_evaluation_briefs():
    closed = {ranked_campaign.LUNA, ranked_campaign.SOL}
    for cell, (block, requested, model, _) in email_rl.CELLS.items():
        if model in closed or requested in closed:
            assert block == "closed_eval"
            assert all(not brief.startswith("ER-train-") for brief in email_rl.slot_briefs(cell))
            assert email_rl.manifest(cell)["arms"][0]["model"] == model
    assert "train" not in email_rl.BLOCKS["closed_eval"]["splits"]


@pytest.mark.parametrize("cell", email_rl.ROSTERS)
def test_manifest_round_trips_and_loads(cell):
    raw = email_rl.manifest(cell)
    assert json.loads(json.dumps(raw)) == raw
    spec = email_rl.load(json.loads(json.dumps(raw)))
    assert spec.batch_id == BATCHES[cell]
    assert email_rl.roster_for_batch(spec.batch_id) == cell
    assert [c["scenario_id"] for c, _, _ in spec.slots] == [email_rl.scenario_for(b) for b in email_rl.slot_briefs(cell)]
    from lab_arena.collection_experiment import load_experiment

    assert load_experiment(raw, "").batch_id == spec.batch_id


@pytest.mark.parametrize("cell", email_rl.ROSTERS)
def test_request_is_a_strict_single_route_evaluation_body(cell):
    body = email_rl.request_for(cell, "Write to the fixture buyer.")
    model = email_rl.CELLS[cell][2]
    assert body["model"] == model and body["max_tokens"] == email_rl.max_tokens(cell)
    assert body["provider"] == ranked_campaign.provider_policy(model)
    assert body["response_format"] == email_rl.RESPONSE_SCHEMA
    assert ("reasoning" in body) is (email_rl.CELLS[cell][3] is not None)
    with pytest.raises(ValueError):
        email_rl.request_for(cell, " ")


def _authorize(monkeypatch, cell, wire, calls, scope=None):
    model = email_rl.CELLS[cell][2]
    header = SimpleNamespace(provider="openrouter", miner_hotkey="miner")
    scope = scope or dict(namespace=EVALUATION_NAMESPACE, purpose=EVALUATION_PURPOSE, job="job-1", lease="lease-1",
                          request="eval-0")
    token = "fixture-token" * 4
    monkeypatch.setenv("LAB_ARENA_STANDING_VAULT", "1")
    monkeypatch.setenv("LEAD_ORDER_VAULT_CALLER_TOKEN", token)
    def prices(*args, **kwargs):
        assert kwargs.get("roster") == (email_rl.batch_id("sol") if cell == "sol" else None)
        return dict.fromkeys(broker.PRICED_COMPONENTS, "0")

    monkeypatch.setattr(gateway, "route_prices", prices)

    def native(name, params):
        calls.append((name, params.get("p_batch"), params["p_scenario"], params["p_route"]))
        return {"authorized": True, "request_hash": params["p_hash"], "boot": params["p_boot"]}

    db = SimpleNamespace(rpc=Mock(side_effect=native))
    vault = Vault.__new__(Vault)
    vault.boot_id = "boot-1"
    vault._standing_decision = lambda doc: gateway.consume(db, doc, envelope.reservation_mac(token.encode(), doc))
    return Vault._authorize_standing(vault, scope, "POST", urlsplit("/api/v1/chat/completions"), wire, "sealed",
                                     header)


@pytest.mark.parametrize("cell", [c for c in email_rl.ROSTERS if not email_rl.CELLS[c][3] or c in LATER_CELLS])
def test_gateway_admits_only_the_frozen_email_rl_request(monkeypatch, cell):
    model = email_rl.CELLS[cell][2]
    body = email_rl.request_for(cell, "Write to the fixture buyer.")
    wire = ranked_campaign.wire_bytes(body)
    digest = sha256(wire).hexdigest()
    monkeypatch.setattr(email_rl, "request_index", lambda: {(model, digest): (cell, "ER-s451")})
    calls = []
    assert _authorize(monkeypatch, cell, wire, calls) is False
    assert calls == [("collection_consume_evaluation_request_v1", email_rl.batch_id(cell), "ER-s451",
                      email_rl.routes(cell)[model])]
    other = ranked_campaign.wire_bytes(email_rl.request_for(cell, "Write to a different buyer."))
    for tampered, scope in ((other, None), (wire, dict(namespace=EVALUATION_NAMESPACE, purpose=EVALUATION_PURPOSE,
                                                         job="job-1", lease="lease-1", request="eval-1"))):
        with pytest.raises(VaultError):
            _authorize(monkeypatch, cell, tampered, calls, scope)
    if cell == "sol":
        body["provider"]["only"] = ["openai"]
        with pytest.raises(VaultError):
            _authorize(monkeypatch, cell, ranked_campaign.wire_bytes(body), calls)
    assert len(calls) == 1


@pytest.mark.parametrize("cell", ["sol", "luna"])
def test_only_synthetic_sol_worker_names_the_price_exception(cell):
    spec = email_rl.load(email_rl.manifest(cell))
    model = email_rl.CELLS[cell][2]
    intake = SimpleNamespace(claim_pool=Mock(side_effect=[{"model": model}, None]))
    price = Mock(return_value={})
    assert email_rl.run(spec, None, intake, None, None, None, price, None, None) == 0
    price.assert_called_once_with(model, **({"roster": email_rl.batch_id(cell)} if cell == "sol" else {}))


def test_gateway_refuses_frozen_hash_for_another_model(monkeypatch):
    body = email_rl.request_for("kimi", "Write to the fixture buyer.")
    wire = ranked_campaign.wire_bytes(body)
    monkeypatch.setattr(email_rl, "request_index",
                        lambda: {(ranked_campaign.LUNA, sha256(wire).hexdigest()): ("luna", "ER-s451")})
    calls = []
    with pytest.raises(VaultError):
        _authorize(monkeypatch, "kimi", wire, calls)
    assert calls == []


def test_broker_sends_only_the_leased_slot_request(monkeypatch):
    from lab_arena.collection_broker import CollectionBroker, CollectionCallError

    cell = "kimi"
    body = email_rl.request_for(cell, "Write to the fixture buyer.")
    digest = sha256(ranked_campaign.wire_bytes(body)).hexdigest()
    monkeypatch.setattr(email_rl, "slot_hashes", lambda c: (digest, "0" * 64))
    client = CollectionBroker.__new__(CollectionBroker)
    client.job = {"batch_id": BATCHES[cell], "slot": 0, "mode": "live", "budget_microusd": email_rl.CAP_MICROUSD,
                  "model": email_rl.CELLS[cell][2]}
    client.routes = email_rl.routes(cell)
    client.pricing = {}
    monkeypatch.setattr(broker, "max_openrouter_cost_microusd", lambda *a, **k: 10_000)
    sent = []
    client._call = lambda *args, **kwargs: sent.append(args) or {"ok": True}
    assert client.email_rl_draft(body) == {"ok": True}
    assert sent and sent[0][0] == "eval-0"
    client.job = dict(client.job, slot=1)
    with pytest.raises(CollectionCallError):
        client.email_rl_draft(body)
    client.job = dict(client.job, slot=0, batch_id=BATCHES["luna"])
    with pytest.raises(CollectionCallError):
        client.email_rl_draft(body)
    assert len(sent) == 1


def test_parse_draft_requires_the_frozen_fields():
    good = email_rl.parse_draft(json.dumps({"subject": "Hi", "body": "Short note.", "sources": ["s1"]}))
    assert good == {"subject": "Hi", "body": "Short note.", "sources": ["s1"]}
    for bad in ("not json", json.dumps({"subject": "Hi", "body": "x"}),
                json.dumps({"subject": "Hi", "body": "x", "sources": "s1"})):
        with pytest.raises(ValueError):
            email_rl.parse_draft(bad)


def test_install_inputs_checks_the_pinned_block(tmp_path):
    from scripts.collection_email_rl import cli

    block = tmp_path / "block"
    block.mkdir()
    (block / "requests.jsonl").write_text(json.dumps({"id": "x", "payload": {"instruction": "y"}}) + "\n")
    with pytest.raises(ValueError):
        cli(["install-inputs", "--block", "anchors", "--block-dir", str(block), "--directory", str(tmp_path / "in")])
    assert not (tmp_path / "in").exists() or not any((tmp_path / "in").rglob("requests.jsonl"))


def test_migration_keeps_every_910_batch_on_the_job_row_consume_path():
    root = MIGRATION.parent

    def v2(path):
        text = path.read_text()
        start = text.index("FUNCTION public.collection_consume_evaluation_request_v2")
        return set(re.findall(r"pool-[0-9a-f]{64}", text[start:text.index("$$;", start)]))

    previous = v2(root / "910-p-panel-evaluation-roster.sql")
    assert v2(MIGRATION) == previous | {BATCHES[c] for c in BATCHES if c not in LATER_CELLS}
    # 923's and 928's rosters are reached only through v1, bound to the roster the exact request names.
    assert "consume_evaluation_request_v2" not in MIGRATION_923.read_text()
    assert "consume_evaluation_request_v2" not in MIGRATION_928.read_text()


@pytest.mark.parametrize("slot,content,status,stored_draft", [
    (0, "not json", "failed", None),
    (0, "charged", "failed", None),
    (0, "zero", "failed", None),
    (0, "missing", "failed", None),
    (0, "held", "failed", None),
    (0, "receipt", "failed", None),
    (2, "not json", "accepted", None),
    (2, json.dumps({"subject": "Hi", "body": "Short note.", "sources": []}), "accepted",
     {"subject": "Hi", "body": "Short note.", "sources": []}),
])
def test_run_keeps_every_paid_reply_before_settling(tmp_path, monkeypatch, slot, content, status, stored_draft):
    from lab_arena import collection_broker, collection_experiment, collection_prices, collection_workflow

    from lab_arena.collection_journal import WorkflowJournal
    from lab_arena.service import LocalObjectStore

    objects = LocalObjectStore(tmp_path)
    no_reply = content in {"charged", "zero", "missing", "held"}
    cell = "kimi"
    body = email_rl.request_for(cell, "Write to the fixture buyer.")
    # Compute the synthetic manifest and its ID together, outside the live roster cache.
    hashes = list(email_rl.slot_hashes(cell))
    hashes[slot] = email_rl.request_hash(body)
    monkeypatch.setattr(email_rl, "slot_hashes", lambda c: tuple(hashes))
    monkeypatch.setattr(email_rl, "batch_id", email_rl.batch_id.__wrapped__)
    spec = email_rl.load(email_rl.manifest(cell))
    case, arm, _ = spec.slots[slot]
    job = {"job_id": "job-1", "lease_token": "lease", "batch_id": spec.batch_id, "mode": "live",
           "harness_commit": email_rl.SOURCE, "scenario_id": case["scenario_id"], "model": arm["model"],
           "budget_microusd": email_rl.CAP_MICROUSD, "slot": slot, "reward_rate_bps": 13000, "price_microusd": 0,
           "miner_hotkey": "hk", "owner_coldkey": "ck"}
    monkeypatch.setattr(email_rl, "installed_prompt", lambda *a: "Write to the fixture buyer.")
    monkeypatch.setattr(collection_prices, "claim_at_current_price", lambda *a, **k: (job, {}))
    reply = {"choices": [{"message": {"content": content}, "finish_reason": "stop"}]}
    raw = json.dumps(reply).encode()

    class Broker:
        def __init__(self, *a, **k):
            pass

        def email_rl_draft(self, sent):
            assert sent == body
            if no_reply:
                raise RuntimeError("private provider detail")
            wire = ranked_campaign.wire_bytes(sent)
            self.record_exchange("eval-0", sha256(wire).hexdigest(), sha256(raw).hexdigest(), 200, 1234, "gen-1",
                                 wire, raw, vault_receipt={"signature": "private"})
            journal = WorkflowJournal(objects, job["batch_id"], job["job_id"])
            original = journal.read_decision_exchange("eval-0", sha256(wire).hexdigest())
            assert original["request_utf8"].encode() == wire and original["response"].encode() == raw
            assert original["vault_receipt"] == {"signature": "private"}
            if content == "receipt":
                raise RuntimeError("private receipt failure")
            return reply

        def usage(self):
            if content == "missing":
                raise RuntimeError("usage unavailable")
            held = content in ("held", "receipt")
            return {"settled_microusd": 0 if held or content == "zero" else 1234,
                    "inflight_calls": int(held), "reserved_or_uncertain_microusd": 1500 if held else 0,
                    "providers": {"openrouter": {"used": 1, "inflight": int(held)}}}

    finished = []
    monkeypatch.setattr(collection_broker, "CollectionBroker", Broker)
    monkeypatch.setattr(collection_experiment, "finish_pool_job",
                        lambda intake, db, j, st, quality, artifact, epoch: finished.append((st, artifact)))
    owner = lambda hotkey: SimpleNamespace(coldkey="ck")
    args = (spec, None, SimpleNamespace(claim_pool=print), None, objects, None, {}, owner, None)
    if status == "failed":
        with pytest.raises(RuntimeError if no_reply or content == "receipt" else ValueError):
            email_rl.run(*args)
    else:
        assert email_rl.run(*args) == 1
    [(recorded, digest)] = finished
    assert recorded == status
    stored = collection_workflow.read_artifact(objects, spec.batch_id, job["job_id"], email_rl.ARTIFACT_KIND,
                                               {"sha256": digest}, 2_000_000)
    assert stored["draft"] == stored_draft and (stored["error"] is None) == (status == "accepted")
    assert "private" not in json.dumps(stored)
    [row] = email_rl.attempts([dict(job, status=status, artifact_sha256=digest)], objects, cell)
    assert row["status"] == status and row["training_ok"] is False
    if no_reply:
        assert "response" not in stored and "response" not in row
        with pytest.raises(ValueError, match="interruption"):
            email_rl.attempts([dict(job, status="accepted", artifact_sha256=digest)], objects, cell)
    else:
        assert stored["response"] == raw.decode() == row["response"] and stored["cost_microusd"] == 1234
    if content in ("missing", "held", "receipt"):
        assert row["billing_complete"] is False and "microusd" not in row
    else:
        assert row["billing_complete"] is True and row["microusd"] == (0 if content == "zero" else 1234)
