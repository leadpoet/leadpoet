"""Public toy cases only. The private pack is exercised separately by its custodian."""

from hashlib import sha256

import pytest

from lab_arena import collection_sales_workflows as sales, ranked_campaign as ranked


def test_refuse_unpinned_study():
    with pytest.raises(ValueError, match="study differs"):
        sales.SalesWorkflows(b"{}", b"{}")


@pytest.mark.parametrize(
    "text",
    [
        '{"count":true}',
        '{"count":1.0}',
        '{"count":NaN}',
        '{"count":1,"count":1}',
        '{"count":1,"extra":null}',
        "[]",
        "null",
        "1",
        "bad",
        '{"count":"1"}',
    ],
)
def test_exact_field_and_type(text):
    turn = {"checks": {"count": {"mode": "exact", "expected": ranked.digest(1)}}}
    assert not sales._continues(turn, text)
    assert sales._continues(turn, '{"count":1}')


def test_set_and_writing():
    turn = {
        "checks": {
            "x": {"mode": "set", "expected": ranked.digest(["a", "b"])},
            "y": {"mode": "writing", "limit": 2},
        }
    }
    assert sales._continues(turn, '{"x":["b","a"],"y":"Next week"}')
    for x, y in [(["b", "a", "a"], "ok"), (["a", "b"], "   "), (["a", "b"], "three words here")]:
        assert not sales._continues(turn, ranked.wire_bytes(dict(x=x, y=y)))


@pytest.fixture
def toy_study(monkeypatch):
    model = "thinkingmachines/inkling-2-mini"
    turn = dict(
        user="Choose a count.",
        checks={"count": dict(mode="exact", expected=ranked.digest(1))},
        schema=dict(
            type="object",
            properties={"count": {"type": "integer"}},
            required=["count"],
            additionalProperties=False,
        ),
    )
    cases = [
        dict(id=str(i), wave=1, turns=[dict(turn, user=f"Pick {i}."), dict(turn, user="Reconsider.")])
        for i in range(6000)
    ]
    raw = ranked.wire_bytes(
        dict(
            cases=cases,
            assignments={model: [str(i) for i in range(len(cases))]},
            system="A toy game.",
            suite="test",
        )
    )
    plan = ranked.wire_bytes(
        dict(
            suite_sha256="test",
            arms=[
                dict(
                    model=model,
                    revision=ranked.REVISIONS[model],
                    policy=ranked.provider_policy(model),
                    per_turn_provider_microusd=[1489, 1802],
                )
            ],
        )
    )
    monkeypatch.setattr(sales, "TEMPLATES", sha256(raw).hexdigest())
    monkeypatch.setattr(sales, "DESIGN", sha256(plan).hexdigest())
    return sales.SalesWorkflows(raw, plan)


def test_offer_uses_frozen_study_without_trusting_caller_data(toy_study, monkeypatch):
    offer = next(toy_study.manifests())
    fresh = next(toy_study.manifests())
    monkeypatch.setattr(toy_study, "manifests", lambda: pytest.fail("rebuilt the study"))
    first = toy_study.offer(offer)
    first.routes.clear()
    offer["arms"][0]["budget_microusd"] += 1
    with pytest.raises(ValueError, match="unregistered sales offer"):
        toy_study.offer(offer)
    second = toy_study.offer(fresh)
    assert second.routes == fresh["routes"]
    assert second.batch_id == "pool-" + ranked.digest(fresh)
    assert len(second.slots) == len(fresh["cases"])


def test_scopes_and_turn_admission(toy_study):
    study = toy_study
    job = dict(study._slots["0"], reward_rate_bps=13000)
    study.check_slot("0", job)
    for change in (dict(slot=False), dict(attempt=2), dict(reward_rate_bps=12500), dict(budget_microusd=1)):
        with pytest.raises(ValueError):
            study.check_slot("0", dict(job, **change))
    body = study.next_body("0", wave=1, job=job, exchanges=[], identity=None)
    assert len(body["messages"]) == 2
    assert "Reconsider" not in str(body)
    with pytest.raises(ValueError, match="continuation"):
        study.check_claim("0", dict(assistant_history=['{"count":0}']))
    with pytest.raises(ValueError, match="registered wire"):
        study.check_claim("0", dict(assistant_history=['{"count":1}'], request_hash=ranked.digest(body)))


def test_sales_readiness_cannot_be_bypassed_by_renaming_the_scope(monkeypatch):
    import json
    from scripts import collection_evaluation_readiness as ready, queue_priority
    from lab_arena.collection_sales_index import BATCHES

    from lab_arena.collection_sales_index import PILOT, ORIGINAL_LATER, CORRECTED_LATER, LATER_ARMS, STOPPED_GLM
    studies = [pins["batches"] for pins in sales.STUDIES.values()]
    assert len(BATCHES) == 150 + 15 * (len(LATER_ARMS) + 1) + sum(map(len, studies))
    # The stopped registration still loads, but no study owns it, so readiness can never select it.
    assert len(STOPPED_GLM) == 15 and sum(STOPPED_GLM.values()) == 1000
    assert all(set(STOPPED_GLM).isdisjoint(pins) for pins in (PILOT, ORIGINAL_LATER, CORRECTED_LATER, *LATER_ARMS.values()))
    assert sales.arm_of(STOPPED_GLM) is None
    assert LATER_ARMS.keys() == sales.ARMS.keys()
    for model, pins in LATER_ARMS.items():
        assert len(pins) == 15 and sum(pins.values()) == 1000
        assert set(pins).isdisjoint(PILOT | ORIGINAL_LATER | CORRECTED_LATER)
        assert sales.arm_of(pins) == model
        with pytest.raises(ValueError, match="separately"):
            sales.arm_of([*pins, next(iter(PILOT))])
    assert sales.arm_of(PILOT) is None
    assert len(PILOT) == 30 and sum(PILOT.values()) == 600
    for later in (ORIGINAL_LATER, CORRECTED_LATER):
        assert len(later) == 60 and sum(later.values()) == 5400
        assert len(PILOT | later) == 90
    assert set(ORIGINAL_LATER).isdisjoint(CORRECTED_LATER)
    batch = next(iter(BATCHES))
    assert len(ready._sales_commitments([batch])) == BATCHES[batch]
    monkeypatch.setattr(queue_priority, "_ready_batches", lambda ids: ids)
    receipt = json.dumps({"scope": "different", "slots": [[batch]]})
    assert queue_priority._guard([(receipt, 2)], True) == {batch}
    unknown = "pool-" + "f" * 64
    with pytest.raises(ValueError, match="separately"):
        ready._sales_commitments([batch, unknown])
    with pytest.raises(queue_priority.QueuePriorityError, match="Unknown Sales"):
        queue_priority._guard(
            [(json.dumps({"scope": "sales-1000-dev1-test", "slots": [[unknown]]}), 2)], True
        )


def test_public_sales_index_matches_disabled_registration():
    import json
    from pathlib import Path
    from lab_arena.collection_sales_index import BATCHES
    from lab_arena.collection_experiment import load_experiment

    migration = Path(__file__).resolve().parents[2] / "scripts" / "1058-sales-1000-disabled.sql"
    rows = [json.loads(line) for line in migration.read_text().split("$pins$")[1].splitlines()]
    from lab_arena.collection_sales_index import PILOT, ORIGINAL_LATER
    assert PILOT | ORIGINAL_LATER == {row["bid"]: row["slots"] for row in rows}
    assert sum(row["slots"] * row["depth"] for row in rows) == 11076
    with pytest.raises(ValueError, match="unregistered sales"):
        load_experiment({"schema": "sales-1000-dev1", "cases": []}, "")


def test_partial_continuation_cannot_fall_back(tmp_path):
    correction = tmp_path / (sales.SCHEMA + "-category")
    correction.mkdir(mode=0o700)
    with pytest.raises((OSError, ValueError)):
        sales.installed(tmp_path)
    original = tmp_path / sales.SCHEMA
    original.mkdir(mode=0o700)
    for filename in ("templates.json", "design.json"):
        (original / filename).write_bytes(b"{}")
        (correction / filename).write_bytes(b"{}")
        (correction / filename).chmod(0o600)
        (original / filename).chmod(0o600)
    with pytest.raises(ValueError, match="sales study differs"):
        sales.installed(tmp_path)
    linked = tmp_path / "linked"
    linked.mkdir()
    (linked / correction.name).symlink_to(correction)
    with pytest.raises(ValueError, match="invalid sales continuation"):
        sales.installed(linked)


def test_later_arm_keeps_its_own_study_and_binding(tmp_path, monkeypatch):
    from scripts import collection_evaluation_readiness as ready
    from lab_arena import collection_sales_index as index

    model, other = ranked.LUNA, ranked.MINI
    turn = dict(
        user="Choose.",
        checks={"count": dict(mode="exact", expected=ranked.digest(1))},
        schema=dict(type="object", properties={"count": {"type": "integer"}}, required=["count"],
                    additionalProperties=False),
    )

    def bundle(name, count=1000):
        cases = [dict(id=str(i), wave=1 + i % 3, turns=[dict(turn, user=f"Pick {i}.")]) for i in range(count)]
        raw = ranked.wire_bytes(dict(
            cases=cases, assignments={name: [f"{name}-{i}" for i in range(count)]}, system="A toy game.", suite="toy"))
        plan = ranked.wire_bytes(dict(suite_sha256="toy", arms=[dict(
            model=name, revision=ranked.REVISIONS[name], policy=ranked.provider_policy(name),
            per_turn_provider_microusd=[7521])]))
        return raw, plan, (sha256(raw).hexdigest(), sha256(plan).hexdigest())

    raw, plan, pins = bundle(model)
    monkeypatch.setattr(sales, "ARMS", {model: pins})
    root = tmp_path / "sales-1000-dev1-gpt-6-luna"
    root.mkdir(mode=0o700)
    for name, data in (("templates.json", raw), ("design.json", plan)):
        (root / name).write_bytes(data)
        (root / name).chmod(0o600)
    study = sales.installed(tmp_path, model)
    manifests = {"pool-" + ranked.digest(m): m for m in study.manifests()}
    assert {(m["source"], m["templates_sha256"], m["design_sha256"]) for m in manifests.values()} == {
        (sales.CORRECTION_SOURCE, *pins)}
    monkeypatch.setattr(index, "LATER_ARMS", {model: {k: len(m["cases"]) for k, m in manifests.items()}})
    assert sales.arm_of(manifests) == model

    # The gateway reads only this arm's folder, even with the six-model study absent.
    monkeypatch.setattr(ready, "INPUTS", tmp_path)
    sales._gateway_study.cache_clear()
    key = f"{model}-0"
    job = dict(study._slots[key], reward_rate_bps=13000)
    body = study.next_body(key, wave=1, job=job, exchanges=[], identity=None)
    (first, assignment), = [(k, v) for k, v in study.openings.items() if v == key]
    claim = dict(
        model=model, purpose=sales.vault.EVALUATION_PURPOSE, namespace=sales.vault.EVALUATION_NAMESPACE, request="eval-0",
        route="azure", limits=body["provider"]["max_price"], tokens=body["max_tokens"],
        wire_bytes=len(ranked.wire_bytes(body)), request_hash=ranked.digest(body),
        response_schema_sha256="sha256:" + ranked.digest(body["response_format"]),
        initial_messages_sha256=first[1], assistant_history=[],
        **sales.vault._evaluation_request_binding(body["messages"], 0))
    assert sales.gateway_claim(claim) == study._slots[key]
    monkeypatch.setattr(ready, "INPUTS", tmp_path / "not-installed")
    assert sales.gateway_claim(claim) is None
    monkeypatch.setattr(ready, "INPUTS", tmp_path)
    with pytest.raises(ValueError, match="registered wire"):
        sales.gateway_claim(dict(claim, route="openai"))
    # This arm's provider keeps nothing, so no claim may ask for that.
    for value in (False, True, None):
        with pytest.raises(ValueError, match="registered wire"):
            sales.gateway_claim(dict(claim, zero_retention=value))
    assert sales.gateway_claim(dict(claim, initial_messages_sha256="0" * 64)) is None
    assert sales.gateway_claim(dict(claim, model=other)) is None
    sales._gateway_study.cache_clear()

    # Wrong model, missing cases, swapped files and links all fail closed.
    for name, count in ((other, 1000), (model, 999)):
        bad = bundle(name, count)
        monkeypatch.setattr(sales, "ARMS", {model: bad[2]})
        with pytest.raises(ValueError):
            sales.SalesWorkflows(*bad[:2])
    with pytest.raises(ValueError, match="sales study differs"):
        sales.installed(tmp_path, model)
    linked = tmp_path / "linked"
    linked.mkdir()
    (linked / root.name).symlink_to(root)
    with pytest.raises(ValueError, match="invalid sales arm"):
        sales.installed(linked, model)


@pytest.mark.parametrize("model", [ranked.OPUS_56, ranked.FABLE])
def test_the_real_vault_and_gateway_agree_on_a_kept_request(tmp_path, monkeypatch, model):
    """Both sides run here. Only the price list and the database are stand-ins."""
    from types import SimpleNamespace
    from urllib.parse import urlsplit
    from lab_arena import collection_sales_index as index, collection_vault as gateway
    from lead_order_vault.vault import Vault, VaultError
    from scripts import collection_evaluation_readiness as ready

    turn = dict(checks={"count": dict(mode="exact", expected=ranked.digest(1))},
                schema=dict(type="object", properties={"count": {"type": "integer"}}, required=["count"],
                            additionalProperties=False))
    reasoning = {"reasoning": sales.LOW_REASONING} if model in sales.LOW_REASONING_ARMS else {}
    raw = ranked.wire_bytes(dict(
        cases=[dict(id=str(i), wave=1 + i % 3, turns=[dict(turn, user=f"Pick {i}."), dict(turn, user="Again.")])
               for i in range(1000)],
        assignments={model: [f"{model}-{i}" for i in range(1000)]}, system="A toy game.", suite="toy"))
    plan = ranked.wire_bytes(dict(suite_sha256="toy", arms=[dict(
        model=model, revision=ranked.REVISIONS[model], policy=sales.policy(model),
        per_turn_provider_microusd=[400000, 400000], **reasoning)]))
    monkeypatch.setattr(sales, "ARMS", {model: (sha256(raw).hexdigest(), sha256(plan).hexdigest())})
    root = tmp_path / f"sales-1000-dev1-{model.split('/')[1]}"
    root.mkdir(mode=0o700)
    for name, data in (("templates.json", raw), ("design.json", plan)):
        (root / name).write_bytes(data)
        (root / name).chmod(0o600)
    study = sales.installed(tmp_path, model)
    manifests = {"pool-" + ranked.digest(m): len(m["cases"]) for m in study.manifests()}
    monkeypatch.setattr(index, "LATER_ARMS", {model: manifests})
    monkeypatch.setattr(ready, "INPUTS", tmp_path)
    monkeypatch.setattr(gateway, "enabled", lambda: True)
    monkeypatch.setattr(gateway, "route_prices", lambda *a, **kw: dict.fromkeys(gateway.broker.PRICED_COMPONENTS, "0"))
    monkeypatch.setenv("LEAD_ORDER_VAULT_CALLER_TOKEN", "t" * 32)
    sales._gateway_study.cache_clear()
    spent, claims = [], []

    def rpc(name, args):
        spent.append(args["p_model"])
        return dict(authorized=True, request_hash=args["p_hash"], boot=args["p_boot"], observe_credit=False)

    def consume(claim):
        claims.append(claim)
        return gateway.consume(SimpleNamespace(rpc=rpc), claim, gateway.envelope.reservation_mac(b"t" * 32, claim))

    def send(body, decide=consume):
        vault = object.__new__(Vault)
        vault.boot_id, vault._standing_decision = "boot", decide
        scope = dict(namespace=sales.vault.EVALUATION_NAMESPACE, purpose=sales.vault.EVALUATION_PURPOSE,
                     job="job", lease="lease", request=f"eval-{len(body['messages']) // 2 - 1}")
        return Vault._authorize_standing(vault, scope, "POST", urlsplit("/api/v1/chat/completions"),
                                         ranked.wire_bytes(body), "sealed",
                                         SimpleNamespace(provider="openrouter", miner_hotkey="miner"))

    key = f"{model}-0"
    body = study.next_body(key, wave=1, job=dict(study._slots[key], reward_rate_bps=13000), exchanges=[], identity=None)
    assert body["provider"]["zdr"] is False
    assert send(body) is False and spent == [model] and claims[0]["zero_retention"] is False
    # A follow-up turn asks again and is approved again.
    follow = [*body["messages"], dict(role="assistant", content='{"count":1}'), dict(role="user", content="Again.")]
    assert send(sales._body(study._arms[model], follow, turn, 1))["observe_credit"] is False
    assert claims[1]["request"] == "eval-1" and claims[1]["zero_retention"] is False
    spent.pop()
    # Claiming zero retention, changed text and an unregistered request are all refused before any reservation.
    for wrong in ({**body, "provider": {**body["provider"], "zdr": True}},
                  {**body, "max_tokens": 4096},
                  {**body, "messages": [body["messages"][0], dict(role="user", content="A real buyer row.")]}):
        with pytest.raises(VaultError, match="evaluation_reservation_unavailable"):
            send(wrong)
    # The gateway will not price or reserve a claim that hides retention or marks it oddly.
    hidden = {k: v for k, v in claims[0].items() if k != "zero_retention"}
    for claim in (hidden, dict(claims[0], zero_retention=True), dict(claims[0], zero_retention=None)):
        with pytest.raises(ValueError):
            consume(claim)
    assert spent == [model]
    # With no registered study behind it, the same request is refused by name.
    monkeypatch.setattr(sales, "gateway_claim", lambda _: None)
    with pytest.raises(ValueError, match="retention_not_approved"):
        consume(claims[0])
    assert spent == [model]
    sales._gateway_study.cache_clear()


def test_only_astra_and_fable_send_a_reasoning_setting():
    turn = dict(schema=dict(type="object", properties={"count": {"type": "integer"}}, required=["count"],
                            additionalProperties=False))
    messages = [dict(role="system", content="A toy game."), dict(role="user", content="Choose.")]

    def arm(model, **extra):
        return dict(model=model, revision=ranked.REVISIONS[model], policy=sales.policy(model), **extra)

    low = {"effort": "low", "exclude": False}
    body = sales._body(arm(ranked.ASTRA, reasoning=low), messages, turn, 0)
    assert body["reasoning"] == low and body["provider"]["only"] == ["openai"]
    assert "reasoning" not in sales._body(arm(ranked.LUNA), messages, turn, 0)
    # Sol is the one arm that leaves its default route, and it may not fall back to it.
    sol = sales._body(arm(ranked.SOL), messages, turn, 0)
    assert "reasoning" not in sol and sol["provider"] == {**ranked.provider_policy(ranked.SOL), "only": ["openai"]}
    with pytest.raises(ValueError, match="endpoint drift"):
        sales._body(dict(arm(ranked.SOL), policy=ranked.provider_policy(ranked.SOL)), messages, turn, 0)
    # Opus 5.6 and Fable 5.2 state on the wire that their provider keeps requests. Nothing else is relaxed.
    for model, extra in ((ranked.OPUS_56, {}), (ranked.FABLE, {"reasoning": low})):
        kept = sales._body(arm(model, **extra), messages, turn, 0)
        assert kept.get("reasoning") == extra.get("reasoning") and kept["provider"] == {
            "only": ["google-vertex/global"], "zdr": False, "data_collection": "deny", "allow_fallbacks": False,
            "require_parameters": True, "max_price": ranked.max_price(model)}
        with pytest.raises(ValueError, match="endpoint drift"):
            sales._body(dict(arm(model, **extra), policy={**sales.policy(model), "zdr": True}), messages, turn, 0)
    # GLM 5.3 Flash runs on its Sales route at that route's own ceiling. Its P-panel default stays as it was.
    flash = sales._body(arm(ranked.GLM_53_FLASH), messages, turn, 0)
    assert "reasoning" not in flash and flash["provider"] == {
        "only": ["hyperbolic/zdr/bf16"], "zdr": True, "data_collection": "deny", "allow_fallbacks": False,
        "require_parameters": True, "max_price": {"prompt": 0.12, "completion": 0.4, "request": 0}}
    with pytest.raises(ValueError, match="endpoint drift"):
        sales._body(dict(arm(ranked.GLM_53_FLASH), policy=ranked.provider_policy(ranked.GLM_53_FLASH)), messages, turn, 0)
    qwen = sales._body(arm(ranked.QWEN4_35B), messages, turn, 0)
    assert "reasoning" not in qwen and qwen["provider"]["only"] == ["coreweave/bf16"]
    own = (ranked.SOL, ranked.OPUS_56, ranked.FABLE, ranked.GLM_53_FLASH)
    assert all(sales.policy(m) == ranked.provider_policy(m) for m in sales.ARMS if m not in own)
    for bad in (arm(ranked.ASTRA), arm(ranked.ASTRA, reasoning={"effort": "high", "exclude": False}),
                arm(ranked.LUNA, reasoning=low), arm(ranked.SOL, reasoning=low),
                arm(ranked.OPUS_56, reasoning=low), arm(ranked.FABLE)):
        with pytest.raises(ValueError, match="reasoning drift"):
            sales._body(bad, messages, turn, 0)


@pytest.mark.parametrize("model", [ranked.QWEN4_35B, ranked.GLM_53_FLASH])
def test_open_arms_stop_if_their_route_changes(model):
    from lab_arena.collection_prices import ranked_reservation_rates

    route, = sales.policy(model)["only"]
    endpoint = dict(quantization="bf16", max_completion_tokens=131072,
                    supported_parameters=[*ranked.REQUIRED_PARAMETERS, "reasoning"],
                    pricing=ranked_reservation_rates(model, route))
    ranked.validate_catalog(model, endpoint, route)
    dearer = {**endpoint["pricing"], "completion": "0.00000041"}
    for change in (dict(quantization="fp8"), dict(quantization=None), dict(max_completion_tokens=8192),
                   dict(max_completion_tokens=None), dict(pricing=dearer),
                   dict(supported_parameters=["reasoning"]),
                   dict(supported_parameters=[*ranked.REQUIRED_PARAMETERS])):
        with pytest.raises(ValueError):
            ranked.validate_catalog(model, {**endpoint, **change}, route)


@pytest.mark.parametrize("model,named", [(ranked.ASTRA, True), (ranked.SOL, True), (ranked.OPUS_56, True),
                                         (ranked.FABLE, True), (ranked.LUNA, False),
                                         (ranked.QWEN4_35B, False), (ranked.GLM_53_FLASH, False)])
def test_worker_names_the_retention_roster_only_for_the_approved_arms(monkeypatch, model, named):
    from types import SimpleNamespace
    from lab_arena import collection_prices, collection_sales_worker as worker, collection_vault

    spec = SimpleNamespace(raw={"source": "s"}, routes={model: "route"}, batch_id="pool-registered")
    seen = []
    monkeypatch.setattr(collection_vault, "client", lambda: None)
    monkeypatch.setattr(collection_prices, "claim_at_current_price",
                        lambda claim, pricing, before_claim: (pricing(model), (None, None))[1])
    study = SimpleNamespace(offer=lambda raw: spec)
    intake = SimpleNamespace(claim_pool=lambda *a, **kw: None)
    assert worker.execute(spec, study, intake, None, None, None, lambda m, **kw: seen.append((m, kw)),
                          None, None, None, None) == 0
    assert seen == [(model, {"roster": "pool-registered"} if named else {})]


@pytest.mark.parametrize("model", list(sales.ARMS))
def test_gateway_prices_the_exact_route_every_later_arm_sends(monkeypatch, model):
    """GLM 5.4's first ten jobs were refused before sending because this lookup had no entry for its route."""
    from types import SimpleNamespace
    from lab_arena import broker, collection_broker, collection_sales_index as index, collection_vault as gateway

    policy, batch, digest = sales.policy(model), next(iter(index.LATER_ARMS[model])), "sha256:" + "a" * 64
    route, = policy["only"]
    monkeypatch.setattr(sales, "gateway_claim", lambda _: dict(scenario_id="Sales1000w1d1-s1", batch_id=batch))
    monkeypatch.setattr(gateway, "enabled", lambda: True)
    monkeypatch.setenv("LEAD_ORDER_VAULT_CALLER_TOKEN", "t" * 32)

    def quote(routes, models=None, roster=None, **_):
        assert routes[model] == route and models in (None, [model])
        assert collection_broker.batch_versions(routes)[model] == ranked.REVISIONS[model]
        return {"models": {model: dict.fromkeys(broker.PRICED_COMPONENTS, "0")}}

    monkeypatch.setattr(gateway, "endpoint_prices", quote)
    gateway.route_prices.cache_clear()
    sent = []

    def rpc(name, args):
        sent.append((name, args["p_batch"], args["p_model"], args["p_route"]))
        return dict(authorized=True, request_hash=digest, boot="boot")

    claim = dict(job="job", lease="lease", request="eval-0", boot="boot", envelope_hash=digest, hotkey="miner",
                 request_hash=digest, model=model, route=route, limits=policy["max_price"], tokens=8192, wire_bytes=2000,
                 namespace=sales.vault.EVALUATION_NAMESPACE, purpose=sales.vault.EVALUATION_PURPOSE,
                 response_schema_sha256=digest, initial_messages_sha256=digest, assistant_history=[])
    mac = gateway.envelope.reservation_mac(b"t" * 32, claim)
    assert gateway.consume(SimpleNamespace(rpc=rpc), claim, mac)["authorized"] is True
    assert sent == [("collection_consume_evaluation_request_v1", batch, model, route)]
    gateway.route_prices.cache_clear()
