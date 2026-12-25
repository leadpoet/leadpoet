"""A matched study on toy cases: pinned, installed, claimed, exported and turned into migrations. No private case."""

from hashlib import sha256
import json
from pathlib import Path
import re

from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat
import pytest

from lab_arena import collection_sales_index as index, collection_sales_workflows as sales, ranked_campaign as ranked
from lead_order_vault import trust, vault
from lead_order_vault.envelope import RECEIPT_SCHEMA
from scripts import collection_evaluation_readiness as ready, export_sales_study as export, prepare_sales_study as prepare

MODELS = (ranked.MUSE_GLIMMER, ranked.MISTRAL_5_FLASH)
NAME, SOURCE = "fresh-toy-832", "a" * 40


def bundle(waves=(100, 28), limit=9216):
    """Cases of one and two turns, three of one to five of two, and a first page above Sales 1000's 6,144 bytes."""
    turn = dict(checks={"count": dict(mode="exact", expected=ranked.digest(1))},
                schema=dict(type="object", properties={"count": {"type": "integer"}}, required=["count"],
                            additionalProperties=False))
    total = sum(waves)
    cases = [dict(id=str(i), wave=1 if i < waves[0] else 2, turns=[
        dict(turn, user=f"Pick {i}." + " The shelf is full." * 330), *([dict(turn, user="Again.")] if i % 8 > 2 else [])])
        for i in range(total)]
    price = {ranked.MUSE_GLIMMER: (.3, 1.2), ranked.MISTRAL_5_FLASH: (.105, .3)}
    arms = [dict(model=m, revision=ranked.REVISIONS[m], policy=sales.policy(m), input_bytes=limit,
                 per_turn_provider_microusd=[-int(-1.02 * ((limit + 8192 * i) * price[m][0] + 8192 * price[m][1]) // 1)
                                             for i in range(2)]) for m in MODELS]
    limits = []
    for wave in sorted({c["wave"] for c in cases}):
        mine = [(a, len(c["turns"])) for a in arms for c in cases if c["wave"] == wave]
        limits.append(dict(wave=wave, assignments=len(mine), requests=sum(d for _, d in mine),
                           provider_microusd=sum(sum(a["per_turn_provider_microusd"][:d]) for a, d in mine)))
    templates = ranked.wire_bytes(dict(cases=cases, assignments={m: [f"{m}-{i}" for i in range(total)] for m in MODELS},
                                       system="A toy game.", suite="toy"))
    design = ranked.wire_bytes(dict(suite_sha256="toy", prefix="SalesFreshToy", arms=arms, assignments=2 * total,
                                    wave_limits=limits))
    return templates, design


@pytest.fixture
def study(tmp_path, monkeypatch):
    templates, design = bundle()
    entry, rows, scopes = prepare.pin(NAME, SOURCE, templates, design)
    monkeypatch.setitem(sales.STUDIES, NAME, entry)
    monkeypatch.setattr(index, "BATCHES", index.BATCHES | entry["batches"])
    monkeypatch.setattr(ready, "INPUTS", tmp_path)
    root = tmp_path / NAME
    root.mkdir(mode=0o700)
    for name, data in (("templates.json", templates), ("design.json", design)):
        (root / name).write_bytes(data)
        (root / name).chmod(0o600)
    sales._gateway_study.cache_clear()
    yield sales.installed(tmp_path, NAME), entry, rows, scopes
    sales._gateway_study.cache_clear()


def claim(body, history):
    turn = len(history)
    return dict(
        model=body["model"], purpose=vault.EVALUATION_PURPOSE, namespace=vault.EVALUATION_NAMESPACE, request=f"eval-{turn}",
        route=body["provider"]["only"][0], limits=body["provider"]["max_price"], tokens=body["max_tokens"],
        wire_bytes=len(ranked.wire_bytes(body)), request_hash=ranked.digest(body),
        response_schema_sha256="sha256:" + ranked.digest(body["response_format"]),
        initial_messages_sha256="sha256:" + ranked.digest(body["messages"][:2]), assistant_history=history,
        **vault._evaluation_request_binding(body["messages"], turn))


def test_both_models_share_the_cases_and_no_earlier_batch(study):
    loaded, entry, rows, scopes = study
    assert len(rows) == len(entry["batches"]) == 8 and sum(entry["batches"].values()) == 256
    earlier = set(index.PILOT) | set(index.CORRECTED_LATER) | {b for pins in index.LATER_ARMS.values() for b in pins}
    assert earlier.isdisjoint(entry["batches"])
    assert sales.arm_of(entry["batches"]) == NAME
    with pytest.raises(ValueError, match="separately"):
        sales.arm_of([*entry["batches"], next(iter(index.PILOT))])
    assert {m["source"] for m in loaded.manifests()} == {SOURCE}
    assert {c["scenario_id"].split("w")[0] for m in loaded.manifests() for c in m["cases"]} == {"SalesFreshToy"}
    assert sum(s["slot_count"] for s in scopes) == 256 and sum(s["opening"] for s in scopes) == 4
    # The workers load each offer only with its registered number of slots.
    from lab_arena.collection_experiment import load_experiment
    for manifest in loaded.manifests():
        assert load_experiment(manifest, "").batch_id in entry["batches"]
    # Every registered batch is what the readiness check counts before any selection.
    batch = next(iter(entry["batches"]))
    assert len(ready._sales_commitments([batch])) == entry["batches"][batch]


def test_longer_pages_pass_only_under_their_own_allowance(study):
    loaded, *_ = study
    for model in MODELS:
        key = f"{model}-0"
        body = loaded.next_body(key, wave=1, job=dict(loaded._slots[key], reward_rate_bps=13000), exchanges=[], identity=None)
        assert 6144 < sales.broker.bounded_input_tokens(body) <= 9216
        arm = {k: v for k, v in loaded._arms[model].items() if k != "input_bytes"}
        with pytest.raises(ValueError, match="exceeds reservation"):
            sales._body(arm, body["messages"], loaded._cases[0]["turns"][0], 0)
    small = bundle(limit=6144)
    with pytest.raises(ValueError, match="exceeds reservation"):
        entry, *_ = prepare.pin("fresh-small-832", SOURCE, *small)
        sales.STUDIES["fresh-small-832"] = entry
        try:
            tight = sales.SalesWorkflows(*small)
            key = f"{MODELS[0]}-0"
            tight.next_body(key, wave=1, job=dict(tight._slots[key], reward_rate_bps=13000), exchanges=[], identity=None)
        finally:
            del sales.STUDIES["fresh-small-832"]


def test_the_gateway_finds_the_study_beside_sales_1000(study, tmp_path):
    loaded, *_ = study
    for model in MODELS:  # Mistral also has its own Sales 1000 arm, which is not installed here
        key = f"{model}-3"
        body = loaded.next_body(key, wave=1, job=dict(loaded._slots[key], reward_rate_bps=13000), exchanges=[], identity=None)
        assert sales.gateway_claim(claim(body, [])) == loaded._slots[key]
        turn = loaded._cases[3]["turns"][1]
        talk = [*body["messages"], dict(role="assistant", content='{"count":1}'), dict(role="user", content="Again.")]
        second = sales._body(loaded._arms[model], talk, turn, 1)
        assert sales.gateway_claim(claim(second, ['{"count":1}'])) == loaded._slots[key]
        with pytest.raises(ValueError, match="continuation"):
            sales.gateway_claim(claim(second, ['{"count":2}']))
        with pytest.raises(ValueError, match="registered wire"):
            sales.gateway_claim(dict(claim(body, []), route="openai"))
    assert sales.gateway_claim(dict(claim(body, []), initial_messages_sha256="sha256:" + "0" * 64)) is None


def test_unequal_models_and_changed_files_are_refused(study, tmp_path, monkeypatch):
    _, entry, *_ = study
    templates, design = bundle()
    data = json.loads(templates)
    data["assignments"][MODELS[1]].pop()
    raw = ranked.wire_bytes(data)
    monkeypatch.setitem(sales.STUDIES, NAME, dict(entry, templates=sha256(raw).hexdigest()))
    with pytest.raises(ValueError, match="models or cases differ"):
        sales.SalesWorkflows(raw, design)
    monkeypatch.setitem(sales.STUDIES, NAME, entry)
    (tmp_path / NAME / "design.json").write_bytes(design + b" ")
    with pytest.raises(ValueError, match="study differs"):
        sales.installed(tmp_path, NAME)


class Store:
    """The private object store: what the worker wrote for each job."""

    def __init__(self):
        self.kept = {}

    def put(self, ref, data):
        self.kept[ref] = data

    def get_bounded(self, ref, limit):
        return self.kept[ref]

    def get_optional_bounded(self, ref, limit):
        return self.kept.get(ref)


def test_one_selection_may_hold_both_studies(study, tmp_path, monkeypatch):
    """The readiness probe checks each batch against its own study, and still refuses any other mix."""
    first, other = study[1], "fresh-other-832"
    templates, design = bundle(waves=(20, 4), limit=10240)
    design = design.replace(b"SalesFreshToy", b"SalesFreshOther")
    entry, _, _ = prepare.pin(other, SOURCE, templates, design)
    monkeypatch.setitem(sales.STUDIES, other, entry)
    monkeypatch.setattr(index, "BATCHES", index.BATCHES | entry["batches"])
    root = tmp_path / other
    root.mkdir(mode=0o700)
    for name, data in (("templates.json", templates), ("design.json", design)):
        (root / name).write_bytes(data)
        (root / name).chmod(0o600)
    release = tmp_path / "release"
    release.mkdir()
    (release / "lab_arena").symlink_to(Path(sales.__file__).parent)
    monkeypatch.setattr(ready, "_live_release", lambda: (release, "a" * 40))
    monkeypatch.setattr(ready, "_check_export_reader", lambda *a: None)
    ids = [next(iter(first["batches"])), *entry["batches"]]
    proof = ready.probe_local(ids, staged=False)
    assert proof["reservations_checked"] == sum((first["batches"] | entry["batches"])[b] for b in ids)
    with pytest.raises(ValueError, match="separately"):
        ready.probe_local([*ids, next(iter(index.PILOT))], staged=False)


def test_the_export_checks_every_signature_and_keeps_failed_jobs(study):
    from lab_arena.collection_journal import WorkflowJournal
    from lab_arena.collection_workflow import store_artifact

    loaded, entry, *_ = study
    key = ec.generate_private_key(ec.SECP256K1())
    identity = {"receipts": {"public_key": key.public_key().public_bytes(
        Encoding.X962, PublicFormat.CompressedPoint).hex()}}
    store, jobs = Store(), {}

    def exchange(job, body, index, text):
        raw = json.dumps(dict(id=f"gen-{job['job_id']}-{index}", model=body["model"], choices=[
            dict(finish_reason="stop", message=dict(role="assistant", content=text))])).encode()
        doc = dict(schema=RECEIPT_SCHEMA, provider="openrouter", method="POST", outcome="response", response_status=200,
                   standing_job=job["job_id"], miner_hotkey=job["miner_hotkey"], standing_request=f"eval-{index}",
                   request_sha256=ranked.digest(body), response_sha256=sha256(raw).hexdigest(),
                   generation_id=f"gen-{job['job_id']}-{index}", **vault._evaluation_response_binding(body["messages"], raw))
        signed = dict(document=doc, signature=key.sign(trust.canonical(doc), ec.ECDSA(hashes.SHA256())).hex())
        return dict(id=f"eval-{index}", request_sha256=doc["request_sha256"], response_sha256=doc["response_sha256"],
                    cost_microusd=900, generation_id=doc["generation_id"], response=raw.decode(), vault_receipt=signed)

    def play(slot, replies, status):
        """A job that got these replies. It keeps each turn at once, and an artifact only when it was accepted."""
        name = f"{MODELS[1]}-{slot}"
        expected = loaded._slots[name]
        job = dict(expected, job_id=f"job-{slot}", miner_hotkey="miner", status=status, price_microusd=1170)
        done, talk = [], [dict(role="system", content="A toy game.")]
        for i, text in enumerate(replies):
            turn = loaded._cases[slot]["turns"][i]
            talk.append(dict(role="user", content=turn["user"]))
            done.append(exchange(job, sales._body(loaded._arms[MODELS[1]], talk, turn, i), i, text))
            talk.append(dict(role="assistant", content=text))
            WorkflowJournal(store, job["batch_id"], job["job_id"]).save(
                f"sales-turn-{i}", dict(exchange=done[-1], latency_ms=1000 + i, status=200))
        if status == "accepted":
            ref = store_artifact(store, job["batch_id"], job["job_id"], "sales-evaluation", dict(
                job_id=job["job_id"], slot=job["slot"], exchanges=done, latency_ms=[1000 + i for i in range(len(done))],
                settled_microusd=900 * len(done)))
            job["artifact_sha256"] = ref["sha256"]
        jobs.setdefault(job["batch_id"], []).append(job)
        return name

    whole, lost, silent, wrong = (play(3, ['{"count":1}'] * 2, "accepted"), play(4, ['{"count":1}'], "failed"),
                                  play(5, [], "failed"), play(6, ['{"count":2}'], "accepted"))
    play(7, [], "claimed")
    read = lambda: {r["assignment"]: r for r in export.rows(  # noqa: E731
        loaded, entry["batches"], lambda batch: jobs.get(batch, []), store, identity)}
    found = read()
    assert {k: (r["status"], len(r["turns"])) for k, r in found.items()} == {
        whole: ("accepted", 2), lost: ("failed", 1), silent: ("failed", 0), wrong: ("accepted", 1)}
    assert [t["latency_ms"] for t in found[whole]["turns"]] == [1000, 1001]
    assert set(found[whole]["turns"][0]) == {"request_sha256", "response", "cost_microusd", "latency_ms"}
    ref = next(k for k in store.kept if "/sales-turn-0-" in k and "job-4" in k)
    was = store.kept[ref]
    store.kept[ref] = was.replace(b'count\\\\\\"', b'coumt\\\\\\"')
    assert store.kept[ref] != was
    with pytest.raises(ValueError, match="did not match"):
        read()
    store.kept[ref] = was
    identity["receipts"]["public_key"] = ec.generate_private_key(ec.SECP256K1()).public_key().public_bytes(
        Encoding.X962, PublicFormat.CompressedPoint).hex()
    with pytest.raises(trust.TrustError):
        read()


def test_a_second_attempt_stops_the_export(study):
    loaded, entry, *_ = study
    slot = loaded._slots[f"{MODELS[0]}-3"]
    job = dict(slot, job_id="again", status="failed", attempt=2)
    with pytest.raises(ValueError, match="second attempt"):
        list(export.rows(loaded, [slot["batch_id"]], lambda _: [job], Store(), None))


def test_the_migrations_differ_from_the_reviewed_ones_only_where_named(study):
    _, entry, rows, scopes = study
    files = prepare.migrations("sales-fresh-toy", "Fresh toy", entry, rows, scopes, 1188)
    assert [n.split("-")[0] for n in files] == ["1188", "1189", "1190"]
    for name, text in files.items():
        assert "Qwen4" not in text and "qwen" not in text and "Sales 1000" not in text and "eval_1182" not in text, name
        assert not re.search(r"\bmodel_id\b|\broute_id\b", text)
    register = files["1188-fresh-toy-register.sql"]
    assert register.count("fewer") == 0 and "must open exactly 4 pairs" in register
    assert "At most 2 of 200 may fail." in files["1190-open-fresh-toy-wave-2.sql"]
    # A study that fits in one wave has nothing to open later.
    small = bundle(waves=(48,))
    assert len(prepare.migrations("sales-fresh-toy", "Fresh toy", *prepare.pin("fresh-one-832", SOURCE, *small), 1188)) == 2
    with pytest.raises(ValueError, match="already registered"):
        prepare.pin(NAME, SOURCE, *bundle())


def test_the_module_text_loads_back(study):
    _, entry, *_ = study
    space = {}
    exec(prepare.module({NAME: entry}), space)
    assert space["STUDIES"] == {NAME: entry}
