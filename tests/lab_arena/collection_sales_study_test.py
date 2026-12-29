"""A matched study on toy cases: pinned, installed, claimed, exported and turned into migrations. No private case."""

from hashlib import sha256
import json
from pathlib import Path
import re
from types import SimpleNamespace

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
        response_schema_sha256="sha256:" + ranked.digest(body.get("response_format")),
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
    monkeypatch.setattr(ready, "_check_export_readers", lambda *a: None)
    ids = [next(iter(first["batches"])), *entry["batches"]]
    proof = ready.probe_local(ids, staged=False)
    assert proof["reservations_checked"] == sum((first["batches"] | entry["batches"])[b] for b in ids)
    with pytest.raises(ValueError, match="separately"):
        ready.probe_local([*ids, next(iter(index.PILOT))], staged=False)


def ledger(loaded, key):
    """(store, jobs by batch, play) for jobs whose replies were signed with this vault key."""
    from lab_arena.collection_journal import WorkflowJournal
    from lab_arena.collection_workflow import store_artifact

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

    return store, jobs, play


def test_the_export_checks_every_signature_and_keeps_failed_jobs(study):
    loaded, entry, *_ = study
    key = ec.generate_private_key(ec.SECP256K1())
    identity = {"receipts": {"public_key": key.public_key().public_bytes(
        Encoding.X962, PublicFormat.CompressedPoint).hex()}}
    store, jobs, play = ledger(loaded, key)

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


@pytest.fixture
def live(study, tmp_path, monkeypatch):
    """The whole command: a real vault on loopback TLS and the real database client. Faked: SQL answers, S3, Base."""
    import httpx

    from lab_arena import service, store as database
    from lead_order_vault.vault import make_handler
    from tests.lead_order_vault import vault_test as fixture

    store, jobs, play = ledger(study[0], fixture.RECEIPTS)
    play(3, ['{"count":1}'] * 2, "accepted")
    play(4, ['{"count":1}'], "failed")
    file, out, seen = tmp_path / "gateway.env", tmp_path / "replies.jsonl", dict(rpc=0, s3=[])
    file.write_text("LAB_ARENA_SUPABASE_URL=https://db.example.test\nLAB_ARENA_SERVICE_KEY=sb_secret_file\n"
                    "LAB_ARENA_BUCKET=file-bucket\nLAB_ARENA_OBJECT_PREFIX=arena\n")
    for name in ("SUPABASE_URL", "SERVICE_KEY", "BUCKET", "OBJECT_PREFIX"):  # the shell never answers for the file
        monkeypatch.setenv(f"LAB_ARENA_{name}", "from-the-shell")
    monkeypatch.delenv("LEAD_ORDER_VAULT_CALLER_TOKEN", raising=False)

    def answer(request):
        assert str(request.url) == "https://db.example.test/rest/v1/rpc/collection_batch_jobs_v1"
        assert request.headers["apikey"] == "sb_secret_file"
        seen["rpc"] += 1
        return httpx.Response(200, json=jobs.get(json.loads(request.content)["p_batch"], []))

    monkeypatch.setattr(database, "create_http1_client", lambda *a, **k: httpx.Client(transport=httpx.MockTransport(answer)))
    monkeypatch.setattr(service, "S3ObjectStore", lambda bucket, prefix: seen["s3"].append((bucket, prefix)) or store)
    fixture._base(monkeypatch)
    running, tls = fixture._tls_vault()
    with fixture._serving(make_handler(running), tls) as (_, url):
        deployment = fixture._boot_deployment(url, tls[1])
        monkeypatch.setattr(trust, "load_deployment", lambda: deployment)
        yield SimpleNamespace(
            file=file, out=out, seen=seen, jobs=jobs, store=store, deployment=deployment,
            base=lambda **how: fixture._base(monkeypatch, **how),
            run=lambda: export.main([NAME, "--inputs", str(tmp_path), "--environment-file", str(file), "--out", str(out)]))


def test_the_command_reads_the_file_and_proves_the_vault_itself(study, live, capsys):
    live.run()
    printed = capsys.readouterr().out
    assert json.loads(printed) == dict(jobs=dict(accepted=1, failed=1), registered=256, settled_microusd=2700)
    lines = [json.loads(line) for line in live.out.read_text().splitlines()]
    assert {line["assignment"]: len(line["turns"]) for line in lines} == {f"{MODELS[1]}-3": 2, f"{MODELS[1]}-4": 1}
    assert live.out.stat().st_mode & 0o777 == 0o600 and live.seen == dict(
        rpc=len(study[1]["batches"]), s3=[("file-bucket", "arena")])
    with pytest.raises(FileExistsError):  # never over an earlier export
        live.run()


@pytest.mark.parametrize("name", ["SUPABASE_URL", "SERVICE_KEY", "BUCKET"])
@pytest.mark.parametrize("left", ["", "LAB_ARENA_{}=\n"], ids=["absent", "empty"])
def test_a_missing_variable_is_named_before_anything_is_read(live, capsys, name, left):
    kept = [line for line in live.file.read_text().splitlines(True) if not line.startswith(f"LAB_ARENA_{name}=")]
    live.file.write_text("".join(kept) + left.format(name))
    with pytest.raises(SystemExit):
        live.run()
    said = capsys.readouterr().err
    assert f"does not set LAB_ARENA_{name}\n" in said and "sb_secret" not in said
    assert not live.out.exists() and live.seen == dict(rpc=0, s3=[])


@pytest.mark.parametrize("change,message", [
    (dict(app_id="ee" * 20), "different app id"),
    (dict(kms_root_public_key="02" + "11" * 32), "does not chain"),
    (dict(compose_hash="dd" * 32), "reviewed TDX deployment"),
    (None, "compose_hash_not_approved")], ids=["app", "root", "build", "base"])
def test_another_vault_is_refused_before_anything_is_read(live, change, message):
    if change:
        live.deployment.update(change)
    else:
        live.base(approved=False)
    with pytest.raises(trust.TrustError, match=message):
        live.run()
    assert not live.out.exists() and live.seen == dict(rpc=0, s3=[])


@pytest.mark.parametrize("job", ["job-3", "job-4"], ids=["accepted", "failed"])
def test_one_bad_signature_leaves_no_file(study, live, job, capsys):
    """The signature is changed before it is stored, so only the vault's key can tell."""
    store, jobs, play = ledger(study[0], ec.generate_private_key(ec.SECP256K1()))
    play(3, ['{"count":1}'] * 2, "accepted") if job == "job-3" else play(4, ['{"count":1}'], "failed")
    (batch, (forged,)), = jobs.items()
    live.jobs[batch] = [forged if row["job_id"] == job else row for row in live.jobs[batch]]
    live.store.kept.update(store.kept)
    with pytest.raises(trust.TrustError, match="signature|signed"):
        live.run()
    assert not live.out.exists() and capsys.readouterr().out == ""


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


def test_disabled_registration_emits_no_opening_or_later_wave(study):
    _, entry, rows, scopes = study
    files = prepare.migrations("sales-fresh-toy", "Fresh toy", entry, rows, scopes, 1188,
                               register_disabled=True)
    assert list(files) == ["1188-fresh-toy-register-disabled.sql"]
    text = next(iter(files.values()))
    assert "max_spend_microusd,false FROM pg_temp.eval_1188_windows" in text
    assert "VALIDATE CONSTRAINT collection_synthetic_key_scope" in text
    assert "a.enabled IS DISTINCT FROM false" in text
    assert "UPDATE arena_ops.approved_scopes" not in text
    assert "DROP TABLE pg_temp.eval_1188_windows;" in text


def test_the_module_text_loads_back(study):
    _, entry, *_ = study
    space = {}
    exec(prepare.module({NAME: entry}), space)
    assert space["STUDIES"] == {NAME: entry}


def opus_example(name):
    """Generate only public toy data with the paired comparison's exact assignment count."""
    _, prefix, count = sales.OPUS_COMPARISONS[name]
    caps = sales.opus_caps(name)
    model = ranked.OPUS_56
    ids = [ranked.digest([name, i]) for i in range(count)]
    schema = dict(type="object", properties={"answer": {"type": "string", "enum": ["A", "B", "C"]}},
                  required=["answer"], additionalProperties=False)
    checks = {"answer": dict(mode="exact", expected=ranked.digest("A"))} if len(caps) > 1 else {}
    cases = [dict(id=a, wave=1, turns=[dict(user=f"Toy task {i} turn {n}", schema=None if name == "opus-confirm-1315" else schema, checks=checks)
                                     for n in range(len(caps))]) for i, a in enumerate(ids)]
    templates = dict(cases=cases, assignments={model: ids}, system=None if name == "opus-confirm-1315" else "Answer the toy.", suite="fictional")
    arm = dict(model=model, revision=ranked.REVISIONS[model], policy=sales.policy(model), input_bytes=6144,
               per_turn_provider_microusd=caps, assignment_digest=ranked.digest(ids),
               reasoning={"effort": "medium", "exclude": False})
    limits = dict(assignments=count, requests=count * len(caps), provider_microusd=sum(caps) * count,
                  emissions_microusd=((13 * sum(caps) + 9) // 10) * count)
    plan = dict(prefix=prefix, suite_sha256="fictional", arms=[arm], wave_limits=[dict(wave=1, **limits)],
                output_limit=8192, reasoning="medium", **limits)
    return ranked.wire_bytes(templates), ranked.wire_bytes(plan)


@pytest.mark.parametrize("name,count", [("opus-decision-1252", 3168), ("opus-confirm-1315", 1440)])
def test_private_opus_wires_checked_on_gateway_without_copying_cases(monkeypatch, tmp_path, name, count):
    from contextlib import contextmanager
    import io
    from lab_arena import collection_sales_studies as studies

    monkeypatch.delitem(studies.STUDIES, name, raising=name == "opus-decision-1252")
    templates, design = map(json.loads, opus_example(name))
    model = ranked.OPUS_56
    arm, = design["arms"]
    hashes = []
    for case in templates["cases"]:
        turn, = case["turns"]
        messages = ([] if name == "opus-confirm-1315" else [dict(role="system", content=templates["system"])]) + [dict(role="user", content=turn["user"])]
        hashes.append(ranked.digest(sales._body(arm, messages, turn, 0, study=name)))
    card = studies.OPUS_COMPARISONS[name][0]
    manifest = design["manifest_sha256"] = ranked.digest([card, hashes])
    keys = templates["assignments"][model] = [ranked.digest([manifest, h]) for h in hashes]
    for key, case in zip(keys, templates["cases"]):
        case["id"] = key
    arm["assignment_digest"] = ranked.digest(keys)
    raw, spec = map(ranked.wire_bytes, (templates, design))
    entry, _, scopes = prepare.pin(name, SOURCE, raw, spec)
    batch, = entry["batches"]
    monkeypatch.setitem(studies.STUDIES, name, entry)
    monkeypatch.setattr(index, "BATCHES", index.BATCHES | entry["batches"])
    with pytest.raises(ValueError, match="unapproved"):
        sales.opus_plan(name)
    monkeypatch.setitem(studies.OPUS_RETENTION_BATCHES, batch, name)
    root = tmp_path / name
    root.mkdir(mode=0o700)
    for file, data in (("templates.json", raw), ("design.json", spec)):
        (root / file).write_bytes(data)
        (root / file).chmod(0o600)
    monkeypatch.setattr(ready, "INPUTS", tmp_path)
    monkeypatch.setattr(ready, "_live_release", lambda: (Path(sales.__file__).parents[1], "a" * 40))
    monkeypatch.setattr(ready, "_check_export_readers", lambda *a: None)
    proof = ready.probe_local([batch], staged=False)
    fields = {"batches", "release", "reservations_checked", "wires_sha256", "opus_inputs_sha256"}
    if name == "opus-confirm-1315":
        from lab_arena import collection_broker
        path = Path(collection_broker.__file__)
        release = tmp_path / "release"
        release.mkdir()
        (release / "lab_arena").symlink_to(path.parent)
        with monkeypatch.context() as changed:
            changed.setattr(ready, "_live_release", lambda: (release, "a" * 40))
            read = Path.read_bytes
            changed.setattr(Path, "read_bytes", lambda p: b"# stale broker" if p == path else read(p))
            with pytest.raises(ValueError, match="broker source drift"):
                ready.probe_local([batch], staged=False)
        with monkeypatch.context() as moved:
            moved.setattr(collection_broker, "__file__", str(release / "lab_arena" / path.name))
            with pytest.raises(ValueError, match="broker import"):
                ready.probe_local([batch], staged=False)
        fields.add("opus_broker_sha256")
        assert proof["opus_broker_sha256"] == sha256(path.read_bytes()).hexdigest()
    assert set(proof) == fields
    assert proof["opus_inputs_sha256"] == ranked.digest({
        name: dict(registration=entry, scopes=sorted(s["scope_sha256"] for s in scopes))})
    assert proof["reservations_checked"] == count
    original = sales.SalesWorkflows.next_body
    with monkeypatch.context() as moved:
        def alter(self, *args, **kwargs):
            body = original(self, *args, **kwargs)
            if kwargs["job"]["slot"] == count - 1:
                body["messages"][-1]["content"] = "different question"
            return body
        moved.setattr(sales.SalesWorkflows, "next_body", alter)
        with pytest.raises(ValueError, match="question or assignment"):
            ready.probe_local([batch], staged=False)

    @contextmanager
    def channel(argv):
        yield SimpleNamespace(stdin=io.StringIO(), stdout=io.StringIO("pong\n")), json.dumps(reply)
    monkeypatch.setattr(ready, "_probe_channel", channel)
    modified = b""

    def git_read(argv, **kw):
        if argv == ["git", "rev-parse", "HEAD"]:
            return "a" * 40
        if argv == ["git", "diff", "--name-only", "a" * 40, "--", "lab_arena/collection_broker.py"]:
            return modified
        assert argv == ["git", "show", "a" * 40 + ":lab_arena/collection_broker.py"]
        return read(path)

    monkeypatch.setattr(ready.subprocess, "check_output", git_read)
    reply = proof.copy()
    with ready.ready_batches([batch]) as ping:
        assert ping() == proof
    if name == "opus-confirm-1315":
        with monkeypatch.context() as windows:
            # A Git-clean Windows checkout can have different physical line endings.
            windows.setattr(Path, "read_bytes", lambda p: read(p).replace(b"\n", b"\r\n") if p == path else read(p))
            with ready.ready_batches([batch]) as ping:
                assert ping() == proof
        modified = b"lab_arena/collection_broker.py\n"
        with pytest.raises(ValueError, match="broker proof"), ready.ready_batches([batch]):
            pytest.fail("a modified operator checkout cannot vouch for the broker")
        modified = b""
        with monkeypatch.context() as dirty:
            stale = b"# same uncommitted broker on operator and collector"
            dirty.setattr(Path, "read_bytes", lambda p: stale if p == path else read(p))
            reply = dict(proof, opus_broker_sha256=sha256(stale).hexdigest())
            with pytest.raises(ValueError, match="broker proof"), ready.ready_batches([batch]):
                pytest.fail("matching edits must not override the approved broker")
        for value in (None, "0" * 64):
            reply = proof.copy()
            if value is None:
                del reply["opus_broker_sha256"]
            else:
                reply["opus_broker_sha256"] = value
            with pytest.raises(ValueError, match="broker proof"), ready.ready_batches([batch]):
                pytest.fail("missing or mismatched collector proof")
    for field, wrong in (("opus_inputs_sha256", "e" * 64), ("opus_inputs_sha256", None), ("release", "b" * 40)):
        reply = {**proof, field: wrong}
        with pytest.raises(ValueError), ready.ready_batches([batch]):
            pytest.fail("changed operator or gateway binding")


def test_routing_selection_checks_both_waves_without_expanding_the_order(monkeypatch):
    from lab_arena import collection_sales_studies as studies
    groups = [[], []]
    ordinary = "pool-" + ranked.digest("other")
    assert ready._readiness_scope([ordinary]) == (ordinary,)
    for name, (_, part, count) in studies.OPUS_ROUTING.items():
        batch = "pool-" + ranked.digest(name)
        groups[part - 1].append(batch)
        monkeypatch.setitem(studies.STUDIES, name, {"batches": {batch: count}})
        monkeypatch.setitem(studies.OPUS_RETENTION_BATCHES, batch, name)
    both = tuple(sorted(groups[0] + groups[1]))
    assert len(both) == 6
    for ordered in groups:
        assert ready._readiness_scope(ordered) == both
    assert list(map(len, groups)) == [4, 2]
    with pytest.raises(ValueError, match="separately"):
        ready._readiness_scope([ordinary, *groups[0]])
    monkeypatch.delitem(studies.OPUS_RETENTION_BATCHES, groups[1][0])
    with pytest.raises(ValueError, match="complete"):
        ready._readiness_scope(groups[0])


def test_opus_workflows_reject_repeats_and_overflow_reordering():
    routing = {"first": (1, 1, 2), "overflow": (1, 2, 2), "other": (2, 1, 1)}
    valid = {"first": ["a", "b"], "overflow": ["c", "d"], "other": ["e"]}
    ready._check_opus_order(routing, valid)
    for change in (dict(first=["a", "a"]), dict(overflow=["a", "x"]),
                   dict(overflow=["0", "1"]), dict(other=["b"])):
        with pytest.raises(ValueError, match="order"):
            ready._check_opus_order(routing, valid | change)


def test_confirm_1315_registration_matches_the_independent_receipt():
    from lab_arena import collection_sales_studies as studies

    name = "opus-confirm-1315"
    bid = "pool-37cb1efa123bf227844d2f26b750bef66fd80f95ea785d3fad8e6eafb477cbca"
    entry = studies.STUDIES[name]
    assert entry["batches"] == {bid: 1440} and index.BATCHES[bid] == 1440
    assert ranked.digest({name: entry}) == "1ad7ce6af75d7e4b7bcef0460c4ca993cb2325df3e8d627b834845bf95910bc5"
    assert bid not in studies.OPUS_RETENTION_BATCHES
    with pytest.raises(ValueError, match="unapproved Opus batch"):
        sales.opus_plan(name)
    card, prefix, count = studies.OPUS_COMPARISONS[name]
    scenarios = [f"{prefix}w1d1-s{i+1}" for i in range(count)]
    receipts = list(sales._receipt_plan(bid, 1, 1, scenarios, ranked.OPUS_56, 192185))
    scopes = [dict(summary, wave=1, opening=i == 0) for i, (_, _, _, summary) in enumerate(receipts)]
    assert [s["slot_count"] for s in scopes] == [2] + [20] * 71 + [18]
    assert prepare.digest_of(scopes) == "90909401441afeaec930142495ff2362cab3ceb1da18a0f3e0a7ce85da536df2"
    ids = [s["scope_sha256"] for s in scopes]
    assert ranked.digest({name: dict(registration=entry, scopes=sorted(ids))}) == (
        "b522f880c62ed7a1910e114e20068a6360c2da98f95a8a02a4e9211dc6baa4c9")
    row = dict(bid=bid, model=ranked.OPUS_56, route="google-vertex/global", wave=1, depth=1,
               slots=count, cap=192185, scopes=ids)
    files = prepare.migrations(card, "Opus Confirm 1315", entry, [row], scopes, 1272, register_disabled=True)
    (filename, sql), = files.items()
    assert filename == "1272-opus-confirm-1315-register-disabled.sql"
    assert Path(prepare.__file__).with_name(filename).read_bytes() == sql.encode()


def test_1252_public_batch_is_distinct_from_retention_approval(monkeypatch):
    from lab_arena import collection_prices as prices, collection_sales_studies as studies

    name = "opus-decision-1252"
    bid = "pool-0b62f29ac5bbbd32e514cec6d1f20b0433a73e140898891f9d4207a8f29d450a"
    entry = sales.STUDIES[name]
    assert entry["batches"] == {bid: 3168} and index.BATCHES[bid] == 3168
    assert entry["models"] == [ranked.OPUS_56] and entry["prefix"] == "OpusOriginalDecision"
    assert entry["source"] == "97a3cd9813dc7eede867fd2a5c68a21872d9ca3d"
    assert (entry["templates"], entry["design"]) == (
        "3fdb3ffd56801197618132d4358881d94e880bf1fc59611e1cd9b8a38e4747dc",
        "84089cff9dd20c1c1ac5321e61ea26e75f0b70fe301f2eb4e902923adf85d556")
    routes = {ranked.OPUS_56: "google-vertex/global"}
    assert studies.OPUS_RETENTION_BATCHES == {bid: name}
    assert prices.sales_safety_routes(bid) == routes
    assert prices.safety_retention_allowed(bid, routes, ranked.OPUS_56)
    assert not prices.safety_retention_allowed(bid, routes, ranked.OPUS_56, correction=True)
    assert not prices.safety_retention_allowed(bid, {ranked.OPUS_56: "google-vertex"}, ranked.OPUS_56)
    assert not prices.safety_retention_allowed(bid, routes, ranked.FABLE)
    assert not prices.safety_retention_allowed("pool-" + "0" * 64, routes, ranked.OPUS_56)

    # Verify the public projection against the approved operator SQL without the private inputs.
    sql = Path(prepare.__file__).with_name("1269-opus-decision-1252-register.sql").read_bytes()
    inventory = json.loads(sql.split(b"$pins$")[1])
    scopes = [summary for _, _, _, summary in sales.opus_plan(name)]
    assert (inventory["bid"], inventory["route"], inventory["model"]) == (bid, routes[ranked.OPUS_56], ranked.OPUS_56)
    assert [s["scope_sha256"] for s in scopes] == inventory["scopes"]
    assert len(scopes) == 160 and sum(s["slot_count"] for s in scopes) == 3168
    assert (scopes[0]["slot_count"], scopes[0]["max_spend_microusd"]) == (2, 384370)
    assert scopes[0]["scope_sha256"] == "a05298f57e7d08255acd737c07d0d75f1e71d0f190057cf27ec671bc4b040157"
    assert ranked.digest({name: dict(registration=entry, scopes=sorted(inventory["scopes"]))}) == (
        "95c3f6d1e229731fee376feb7889b1f62795555d27f26b489c2ebc4b1f9c5746")

    # Withdrawal of the allowance must block even an otherwise unchanged, registered batch.
    monkeypatch.delitem(studies.OPUS_RETENTION_BATCHES, bid)
    assert bid not in studies.OPUS_RETENTION_BATCHES
    assert not studies.approved_opus_batch(bid, ranked.OPUS_56)
    assert prices.sales_safety_routes(bid) is None
    with pytest.raises(ValueError, match="unapproved Opus batch"):
        sales.opus_plan(name)
    with pytest.raises(ValueError, match="already registered"):
        prepare.pin(name, SOURCE, *opus_example(name))


@pytest.mark.parametrize("name", sorted(sales.OPUS_COMPARISONS))
def test_original_opus_needs_separate_approval_and_exact_wire(name, monkeypatch):
    from lab_arena import collection_prices as prices, collection_sales_studies as studies

    # Exercise the pre-registration path with a toy batch, even after a real study is pinned.
    monkeypatch.delitem(studies.STUDIES, name, raising=False)
    model = ranked.OPUS_56
    templates, design = opus_example(name)
    pins, rows, scopes = prepare.pin(name, SOURCE, templates, design)
    only, = rows
    bid = only["bid"]
    count = studies.OPUS_COMPARISONS[name][2]
    assert only["slots"] == count and only["model"] == model and only["route"] == "google-vertex/global"
    caps = (192185, 225608, 259032, 292455)[:only["depth"]]
    assert scopes[0]["slot_count"] == 2 and scopes[0]["max_spend_microusd"] == 2 * sum(caps)
    if name not in studies.OPUS_ROUTING:
        assert only["depth"] == 1 and scopes[0]["max_spend_microusd"] == 384370
    assert sum(s["opening"] for s in scopes) == 1 and sum(s["slot_count"] for s in scopes) == count
    assert name not in sales.STUDIES and bid not in studies.OPUS_RETENTION_BATCHES
    monkeypatch.setitem(sales.STUDIES, name, pins)
    monkeypatch.setattr(index, "BATCHES", index.BATCHES | pins["batches"])
    loaded = sales.SalesWorkflows(templates, design)
    manifest, = loaded.manifests()
    key = next(iter(loaded._slots))
    job = dict(loaded._slots[key], reward_rate_bps=13000)
    body = loaded.next_body(key, wave=1, job=job, exchanges=[], identity=None)
    assert body["reasoning"] == {"effort": "medium", "exclude": False}
    assert body["provider"] == sales.policy(model)
    request = dict(claim(body, []), zero_retention=False)
    # Installing the study, or adding a different batch, is insufficient.
    monkeypatch.setitem(studies.OPUS_RETENTION_BATCHES, "pool-" + "0"*64, name)
    assert prices.sales_safety_routes(bid) is None
    with pytest.raises(ValueError, match="unapproved Opus batch"):
        loaded.offer(manifest)
    with pytest.raises(ValueError, match="unapproved Opus batch"):
        loaded.check_claim(key, request)
    monkeypatch.setitem(studies.OPUS_RETENTION_BATCHES, bid, name)
    assert loaded.offer(manifest).batch_id == bid
    assert loaded.check_claim(key, request) == loaded._slots[key]
    if only["depth"] > 1:
        history = []
        for n in range(1, only["depth"]):
            history.append(' {"answer":"A"} ')
            messages = body["messages"] + [dict(role="assistant", content=history[-1])]
            turn = loaded._cases[0]["turns"][n]
            messages.append(dict(role="user", content=turn["user"]))
            body = sales._body(loaded._arms[model], messages, turn, n, study=name)
            follow = dict(claim(body, history[:]), zero_retention=False)
            assert "checks" not in body and "expected" not in body
            assert loaded.check_claim(key, follow) == loaded._slots[key]
            with pytest.raises(ValueError):
                loaded.check_claim(key, dict(follow, assistant_history=['{"answer":"B"}'] * n))
            with pytest.raises(ValueError):
                loaded.check_claim(key, dict(follow, assistant_history=['{"answer":"A"}'] * n))
    routes = {model: "google-vertex/global"}
    assert prices.safety_retention_allowed(bid, routes, model)
    assert not prices.safety_retention_allowed(bid, routes, model, correction=True)
    assert not prices.safety_retention_allowed(bid, {model: "anthropic"}, model)
    assert not prices.safety_retention_allowed(bid, routes, ranked.FABLE)
    with monkeypatch.context() as changed:
        changed.setitem(studies.STUDIES[name], "models", [ranked.FABLE])
        assert not studies.approved_opus_batch(bid, ranked.FABLE)
        assert prices.sales_safety_routes(bid) is None
    for bad in (claim(body, []), dict(request, zero_retention=True), dict(request, route="openai"),
                dict(request, request_hash=ranked.digest(dict(body, reasoning={"effort": "low", "exclude": False}))),
                dict(request, response_schema_sha256="sha256:" + "0"*64)):
        with pytest.raises(ValueError, match="registered wire"):
            loaded.check_claim(key, bad)
    with pytest.raises(ValueError, match="study differs"):
        sales.SalesWorkflows(templates.replace(b"Toy task 0", b"Different task"), design)
    with pytest.raises(ValueError, match="study differs"):
        sales.SalesWorkflows(templates, design.replace(b"medium", b"low"))


def test_comparison_rejects_changed_design_and_legacy_opus_keeps_its_default(monkeypatch):
    name = "opus-decision-1252"
    monkeypatch.delitem(sales.STUDIES, name, raising=False)
    templates, design = opus_example(name)
    plan = json.loads(design)
    arm, = plan["arms"]
    turn = json.loads(templates)["cases"][0]["turns"][0]
    messages = [{"role": "system", "content": "Answer the toy."}, {"role": "user", "content": turn["user"]}]
    with pytest.raises(ValueError, match="reasoning drift"):
        sales._body(arm, messages, turn, 0)
    unpinned = {k: v for k, v in arm.items() if k != "reasoning"}
    assert "reasoning" not in sales._body(unpinned, messages, turn, 0)
    for bad in (unpinned, dict(arm, reasoning={"effort": "low", "exclude": False}),
                dict(arm, reasoning={"effort": "medium", "exclude": 0}),
                dict(arm, reasoning={"effort": "medium", "exclude": False, "max_tokens": 400})):
        with pytest.raises(ValueError, match="reasoning drift"):
            sales._body(bad, messages, turn, 0, study=name)
    for bad in (dict(arm, input_bytes=8192), dict(arm, assignment_digest="0"*64),
                dict(arm, per_turn_provider_microusd=[192186]),
                dict(arm, policy={**arm["policy"], "allow_fallbacks": True})):
        with pytest.raises(ValueError):
            prepare.pin(name, SOURCE, templates, ranked.wire_bytes(dict(plan, arms=[bad])))
    with pytest.raises(ValueError):
        prepare.pin("unrelated-comparison", SOURCE, templates, design)
    with pytest.raises(ValueError, match="scope differs"):
        prepare.pin(name, SOURCE, templates, ranked.wire_bytes(dict(plan, wave_limits=[])))


def test_comparison_requires_current_reasoning_and_output_capacity(monkeypatch):
    import io
    from lab_arena import collection_prices as prices, collection_sales_studies as studies

    name, bid, model = "opus-decision-1252", "pool-" + "1"*64, ranked.OPUS_56
    _, prefix, count = studies.OPUS_COMPARISONS[name]
    monkeypatch.setitem(studies.STUDIES, name, dict(models=[model], prefix=prefix, batches={bid: count}))
    monkeypatch.setitem(studies.OPUS_RETENTION_BATCHES, bid, name)
    routes = {model: "google-vertex/global"}

    def quote(limit, extra):
        row = dict(tag=routes[model], status=0, model_id=model, name="Google | " + ranked.REVISIONS[model],
                   provider_name="Google", max_completion_tokens=limit,
                   supported_parameters=["max_tokens", "response_format", "structured_outputs", *extra],
                   pricing={"prompt": "0.000004", "completion": "0.00002"})

        def read(request, timeout):
            data = [] if request.full_url.endswith("/endpoints/zdr") else {"id": model, "endpoints": [row]}
            return io.BytesIO(json.dumps({"data": data}).encode())

        return prices.endpoint_prices(routes, roster=bid, open_url=read)

    required = ["reasoning", "reasoning_effort"]
    assert quote(8192, required)["safety_retention"] == {"roster": bid, "models": [model]}
    for limit, extra in ((8191, required), (None, required), (8192, ["reasoning"]), (8192, [])):
        with pytest.raises(prices.CatalogError):
            quote(limit, extra)


def test_overflow_requires_the_four_distinct_settled_first_pairs(monkeypatch):
    from lab_arena import collection_sales_studies as studies

    source = "DO $open$\nBEGIN\n  UPDATE scopes;\nEND $open$;"
    hold = prepare.workflow_opening_guard
    assert hold({"prefix": "OpusOriginalDecision"}, source) == source
    parts = [{"prefix": studies.OPUS_COMPARISONS[n][1], "batches": {"pool-" + "9"*64: count}}
             for n, (_, p, count) in studies.OPUS_ROUTING.items() if p == 2]
    assert len(parts) == 2
    with pytest.raises(ValueError, match="original Opus opening pairs"):
        hold(parts[0], source)
    for name, (depth, part, count) in studies.OPUS_ROUTING.items():
        if part == 1:
            study = dict(prefix=studies.OPUS_COMPARISONS[name][1], models=[ranked.OPUS_56],
                         batches={"pool-" + str(depth)*64: count})
            monkeypatch.setitem(studies.STUDIES, name, study)
    for entry in parts:
        sql = hold(entry, source)
        assert sql.index("collection_evaluation_canary_complete_v1") < sql.index("UPDATE scopes")
        assert all(sql.count("pool-" + str(d)*64) == 1 for d in range(1, 5))
    with pytest.raises(ValueError):
        hold(parts[0], "unexpected")
    with pytest.raises(ValueError):
        hold(dict(parts[0], batches={"pool-" + "1"*64: 78}), source)
