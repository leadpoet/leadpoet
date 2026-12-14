"""Subnet hosted fp4 Inkling-2-Mini C3->C4 failure mining and bf16 SFT/RLOO quarantine."""

from __future__ import annotations

from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZIP_DEFLATED, ZipFile

import pytest

from lab_arena import collection_broker as broker_mod
from lab_arena import collection_experiment as xp
from lab_arena import collection_programs as programs
from lab_arena.collection_intake import (
    GENERATOR_ROUTES,
    HOSTED_STUDENT_ROUTES,
    MODELS,
    STANDING_ROUTES,
)
from lab_arena.collection_judge import QUALIFICATION_JUDGES, digest
from scripts import collection_program_schedule as schedule
from scripts import freeze_sales_sandbox as freeze
from tests.lab_arena.collection_judge_test import PROMPT
from tests.lab_arena.sales_training_freeze_test import row


def _hosted_inkling_row(
    run_id: str,
    rep: int,
    passed: bool,
    *,
    family: str = "P9",
    variant: str = "base",
    ordinal: int | None = None,
):
    r = row(
        run_id,
        programs.INKLING_STUDENT,
        rep,
        passed,
        student=True,
        family=family,
        variant=variant,
        ordinal=ordinal,
    )
    pinned = HOSTED_STUDENT_ROUTES[programs.INKLING_STUDENT]
    r["model_revision"] = pinned.revision
    r["provider_route"] = pinned.tag
    if not passed:
        r["messages"][2]["content"] = f'{{"plan":"wrong-{rep}"}}'
    return r


def test_hosted_student_route_and_standing_isolation():
    # Legacy 6-teacher pilot roster must remain untouched.
    assert len(MODELS) == 6
    assert programs.INKLING_STUDENT not in GENERATOR_ROUTES
    assert programs.INKLING_STUDENT in HOSTED_STUDENT_ROUTES
    assert programs.INKLING_STUDENT in STANDING_ROUTES

    # Default Qwen student still has no reviewed hosted route.
    with pytest.raises(ValueError, match="exact untuned"):
        programs.hosted_student_route()

    route = programs.hosted_student_route("ThinkingMachines/Inkling-2-Mini")
    assert route.revision == "thinkingmachines/inkling-2-mini-20261120"
    assert route.tag == "primeintellect/fp4"
    assert programs.is_hosted_quantized_student(
        "ThinkingMachines/Inkling-2-Mini",
        "thinkingmachines/inkling-2-mini-20261120",
        "primeintellect/fp4",
    )
    assert not programs.is_hosted_quantized_student(
        "ThinkingMachines/Inkling-2-Mini",
        "thinkingmachines/inkling-2-mini-20261120",
        "deepinfra/fp4",
    )
    assert not programs.is_hosted_quantized_student(
        programs.QWEN_STUDENT,
        programs.QWEN_STUDENT_REVISION,
        "primeintellect/fp4",
    )


def test_batch_versions_and_broker_route_guard_for_standing_c3():
    base_routes = {
        **{m: r.tag for m, r in GENERATOR_ROUTES.items()},
        **{m: j.route for m, j in QUALIFICATION_JUDGES.items()},
    }
    versions_6 = broker_mod.batch_versions(base_routes)
    assert programs.INKLING_STUDENT not in versions_6

    standing_routes = {
        **base_routes,
        programs.INKLING_STUDENT: "primeintellect/fp4",
    }
    versions_7 = broker_mod.batch_versions(standing_routes)
    assert (
        versions_7[programs.INKLING_STUDENT]
        == "thinkingmachines/inkling-2-mini-20261120"
    )

    bad_routes = {**base_routes, programs.INKLING_STUDENT: "unapproved/fp4"}
    with pytest.raises(ValueError, match="unverified hosted student route"):
        broker_mod.batch_versions(bad_routes)

    pool_broker = broker_mod.CollectionBroker(
        intake=None,
        database=None,
        transport=None,
        job={"batch_id": "pool-" + "a" * 64, "mode": "live"},
        pricing={"models": {}, "endpoint_providers": {}},
        objects=None,
        routes=standing_routes,
    )
    assert pool_broker._approved_generator_route(
        programs.INKLING_STUDENT, "primeintellect/fp4"
    )
    assert not pool_broker._approved_generator_route(
        programs.INKLING_STUDENT, "deepinfra/fp4"
    )

    non_pool_broker = broker_mod.CollectionBroker(
        intake=None,
        database=None,
        transport=None,
        job={"batch_id": "dv-" + "a" * 64, "mode": "live"},
        pricing={"models": {}, "endpoint_providers": {}},
        objects=None,
        routes=standing_routes,
    )
    assert not non_pool_broker._approved_generator_route(
        programs.INKLING_STUDENT, "primeintellect/fp4"
    )

    # Verify model_call omits enforce_distillable_text for the direct-licensed hosted student
    # in a live standing pool batch, while keeping strict ZDR/no-fallback/data_collection=deny,
    # and still sets enforce_distillable_text=True for catalog-based teachers:
    captured = {}

    def fake_call(request_id, provider, url, content, reserve, *, model=None, timeout=120, deepline_entry=None, with_cost=False):
        assert not with_cost
        captured[model] = json.loads(content)
        return {"choices": [{"message": {"content": "ok"}}]}

    pricing = broker_mod.broker.price_table_from_models_response(
        {
            "data": [
                {"id": programs.INKLING_STUDENT, "pricing": {"prompt": "0.00000006", "completion": "0.00000024"}},
                {"id": programs.FAR, "pricing": {"prompt": "0.0000003", "completion": "0.0000012"}},
            ]
        },
        (programs.INKLING_STUDENT, programs.FAR),
        fetched_at="2026-11-30T00:00:00Z",
    )
    pricing["endpoint_providers"] = {programs.INKLING_STUDENT: "PrimeIntellect", programs.FAR: "DeepInfra"}

    student_broker = broker_mod.CollectionBroker(
        intake=None,
        database=None,
        transport=None,
        job={"batch_id": "pool-" + "b" * 64, "mode": "live", "model": programs.INKLING_STUDENT},
        pricing=pricing,
        objects=None,
        routes=standing_routes,
    )
    student_broker._call = fake_call
    student_broker.model_call(
        "req-ink",
        {
            "model": programs.INKLING_STUDENT,
            "messages": [{"role": "user", "content": "hi"}],
            "tools": [],
            "max_tokens": 64,
        },
    )
    ink_policy = captured[programs.INKLING_STUDENT]["provider"]
    assert "enforce_distillable_text" not in ink_policy
    assert ink_policy["only"] == ["primeintellect/fp4"]
    assert ink_policy["zdr"] is True
    assert ink_policy["data_collection"] == "deny"
    assert ink_policy["allow_fallbacks"] is False

    teacher_broker = broker_mod.CollectionBroker(
        intake=None,
        database=None,
        transport=None,
        job={"batch_id": "pool-" + "b" * 64, "mode": "live", "model": programs.FAR},
        pricing=pricing,
        objects=None,
        routes=standing_routes,
    )
    teacher_broker._call = fake_call
    teacher_broker.model_call(
        "req-far",
        {
            "model": programs.FAR,
            "messages": [{"role": "user", "content": "hi"}],
            "tools": [],
            "max_tokens": 64,
        },
    )
    assert captured[programs.FAR]["provider"]["enforce_distillable_text"] is True

    # Verify model_only_rejection accepts omitted enforce_distillable_text on live pool
    # Inkling C3, rejects explicit False, and still requires True on standard teachers:
    throttle_resp = broker_mod.broker.ProviderResponse(
        429,
        {},
        json.dumps(
            {
                "id": "gen-demo",
                "error": {
                    "code": 429,
                    "message": "Provider rate limit",
                    "metadata": {"error_type": "rate_limit_exceeded"},
                },
            }
        ).encode(),
    )
    assert (
        broker_mod.model_only_rejection(
            captured[programs.INKLING_STUDENT],
            throttle_resp,
            batch="pool-" + "b" * 64,
            mode="live",
        )
        is not None
    )
    bad_ink = deepcopy(captured[programs.INKLING_STUDENT])
    bad_ink["provider"]["enforce_distillable_text"] = False
    assert (
        broker_mod.model_only_rejection(
            bad_ink,
            throttle_resp,
            batch="pool-" + "b" * 64,
            mode="live",
        )
        is None
    )
    bad_teacher = deepcopy(captured[programs.FAR])
    bad_teacher["provider"].pop("enforce_distillable_text", None)
    assert (
        broker_mod.model_only_rejection(
            bad_teacher,
            throttle_resp,
            batch="pool-" + "b" * 64,
            mode="live",
        )
        is None
    )

    # Verify standing vault authorizes Inkling C3 on primeintellect/fp4 without enforce_distillable_text,
    # while rejecting standard teachers missing enforce_distillable_text:
    import base64
    from lead_order_vault import envelope
    from lead_order_vault.vault import UpstreamResponse, VaultError
    from tests.lead_order_vault.vault_test import HOTKEY, VAULT_KEY, _call, _vault

    keys = {"openrouter_api_key": "test-openrouter", "openrouter_management_key": "test-management"}
    consent = {
        "body": {
            "credentials_sha256": "sha256:" + sha256(envelope.canonical(keys)).hexdigest(),
            "task_scope": "sales_sandbox",
        },
        "hotkey": HOTKEY,
    }
    sealed = envelope.seal_standing_keys(consent, {"encryption": {"public_key": VAULT_KEY}}, keys, paid=True)

    upstream_calls = []

    def upstream(method, host, path, headers, body, timeout, max_bytes):
        upstream_calls.append(host)
        if host == "gateway.subnet71.com":
            claim = json.loads(body)
            return UpstreamResponse(
                200,
                [],
                json.dumps(dict(authorized=True, request_hash=claim["request_hash"], boot=claim["boot"])).encode(),
            )
        return UpstreamResponse(200, [], b'{"id":"gen-1","choices":[{"message":{"content":"ok"}}]}')

    vault = _vault(upstream)
    ink_wire = envelope.canonical(captured[programs.INKLING_STUDENT])
    req = _call(
        "https://openrouter.ai/api/v1/chat/completions",
        sealed["envelope"],
        body_b64=base64.b64encode(ink_wire).decode(),
    )
    res = vault.standing_call({"request": req, "standing": {"job": "job-1", "lease": "lease-1", "request": "req-1"}})
    assert res["status"] == 200
    assert upstream_calls == ["gateway.subnet71.com", "openrouter.ai"]

    bad_teacher_wire = envelope.canonical(bad_teacher)
    bad_req = _call(
        "https://openrouter.ai/api/v1/chat/completions",
        sealed["envelope"],
        body_b64=base64.b64encode(bad_teacher_wire).decode(),
    )
    with pytest.raises(VaultError, match="standing_reservation_unavailable"):
        vault.standing_call({"request": bad_req, "standing": {"job": "job-2", "lease": "lease-1", "request": "req-2"}})
    assert upstream_calls == ["gateway.subnet71.com", "openrouter.ai"]

    small = dict(captured[programs.INKLING_STUDENT], model=programs.SMALL_C4_PAIR[0],
                 provider=dict(ink_policy, only=["deepinfra/fp4"]))
    pool = dict(batch="pool-" + "c" * 64, mode="live")
    assert broker_mod.model_only_rejection(small, throttle_resp, **pool) is not None
    assert broker_mod.model_only_rejection(small, throttle_resp) is None

    def call_small(policy):
        body = envelope.canonical(dict(small, provider=policy))
        request = _call("https://openrouter.ai/api/v1/chat/completions", sealed["envelope"],
                        body_b64=base64.b64encode(body).decode())
        return vault.standing_call({"request": request, "standing": {
            "job": "job-small", "lease": "lease-small", "request": "req-small"}})

    for change in ({"only": ["primeintellect/fp4"]}, {"only": ["primeintellect/flex"]},
                   {"enforce_distillable_text": False}, {"zdr": False},
                   {"allow_fallbacks": True}, {"data_collection": "allow"}):
        policy = dict(small["provider"], **change)
        assert broker_mod.model_only_rejection(dict(small, provider=policy), throttle_resp, **pool) is None
        with pytest.raises(VaultError, match="standing_reservation_unavailable"):
            call_small(policy)
    assert upstream_calls == ["gateway.subnet71.com", "openrouter.ai"]
    # Even the exact pair must present a miner's explicit provider grant.
    with pytest.raises(VaultError, match="standing_reservation_unavailable"):
        call_small(small["provider"])
    assert upstream_calls == ["gateway.subnet71.com", "openrouter.ai"]


@pytest.mark.parametrize("diagnostic", [False, True])
@pytest.mark.parametrize("family", ["P9", "P8"])
def test_c3_pack_validates_with_followups_and_reconciles_into_c4(tmp_path, monkeypatch, diagnostic, family):
    prompt = PROMPT
    doc = programs.program("C3", family, "base")
    sid = f"{family}-s{programs.BAND}"
    raw = schedule._pack(
        doc,
        [{"scenario_id": sid}],
        (programs.INKLING_STUDENT,),
        {programs.INKLING_STUDENT: 15_000},
    )
    raw["followups"] = programs.correction_followups(programs.SMALL_C4_PAIR) if family == "P8" else ["C4"]

    spec = xp.load_experiment(raw, prompt)
    assert spec.batch_id.startswith("pool-")
    assert spec.routes[programs.INKLING_STUDENT] == "primeintellect/fp4"

    offers = tmp_path / "offers"
    inputs = tmp_path / "inputs"
    exports = tmp_path / "exports"
    offers.mkdir(mode=0o700)
    inputs.mkdir(mode=0o700)
    (exports / "snapshots").mkdir(mode=0o700, parents=True)
    offer_file = offers / f"{spec.batch_id}.json"
    offer_file.write_text(json.dumps(raw))
    offer_file.chmod(0o600)

    run_id = "00000000-0000-4000-8000-000000000001"
    traj = _hosted_inkling_row(run_id, 1, False, family=family, variant="base", ordinal=0)
    traj["batch_id"] = spec.batch_id
    if diagnostic:
        traj["training_exclusion"] = "unverified_source"
    traj["experiment"]["program"] = doc

    batch_export_dir = exports / spec.batch_id
    batch_export_dir.mkdir(mode=0o700)
    dataset_sha = "b" * 64
    zip_path = batch_export_dir / f"{dataset_sha}.zip"
    with ZipFile(zip_path, "w", compression=ZIP_DEFLATED) as zf:
        zf.writestr(f"trajectories/{run_id}.jsonl", json.dumps(traj) + "\n")
    zip_path.chmod(0o600)
    archive_sha = sha256(zip_path.read_bytes()).hexdigest()

    snap_doc = {
        "schema": "collection.private-export-index.v1",
        "offers": {
            spec.batch_id: {
                sid: {
                    "file": f"{dataset_sha}.zip",
                    "dataset_sha256": f"sha256:{dataset_sha}",
                    "archive_sha256": archive_sha,
                    "released": [run_id],
                }
            }
        },
    }
    snap_bytes = json.dumps(snap_doc).encode()
    snap_sha = sha256(snap_bytes).hexdigest()
    snap_file = exports / "snapshots" / f"{snap_sha}.json"
    snap_file.write_bytes(snap_bytes)
    snap_file.chmod(0o600)
    curr_file = exports / "current.json"
    curr_file.write_text(json.dumps({"snapshot": snap_sha}))
    curr_file.chmod(0o600)

    fake_checkpoint = {
        "messages": traj["messages"][:2],
        "tools": [],
        "state": {},
        "files": {},
        "log": [],
    }
    fake_source = {
        "schema": "collection.funded-student.v1",
        "origin": {
            "batch_id": spec.batch_id,
            "job_id": run_id,
            "artifact_sha256": "c" * 64,
        },
        "scenario_id": sid,
        "student_model": programs.INKLING_STUDENT,
        "source_sha256": "d" * 64,
        "branch_turn": 0,
        "checkpoint": fake_checkpoint,
        "checkpoint_sha256": digest(fake_checkpoint),
        "rejected": traj["messages"][2],
        "rejected_fatal": True,
        "failure": {"reason": "incorrect_terminal_decision", "turn": 0},
        "split": traj["split"],
    }
    import lab_arena.collection_pool_source as pool_source_mod

    monkeypatch.setattr(pool_source_mod, "funded_source", lambda *a, **kw: fake_source)
    staged_packs = []

    def _capture_publish(packs, p, directory, input_pair, *, new_only):
        assert new_only
        out = []
        for c4_raw in packs:
            c4_spec = xp.load_experiment(c4_raw, p)
            staged_packs.append((c4_spec.batch_id, c4_raw))
            (directory / f"{c4_spec.batch_id}.json").write_text(json.dumps(c4_raw))
            (directory / f"{c4_spec.batch_id}.json").chmod(0o600)
            out.append(
                {
                    "batch": c4_spec.batch_id,
                    "slots": len(c4_spec.slots),
                    "program": c4_raw["program"],
                    "max_microusd": c4_raw["budget_microusd"],
                }
            )
        return out

    monkeypatch.setattr(schedule, "publish", _capture_publish)
    pins = []
    options = {}
    if family == "P8":
        assert schedule.stage_followups(
            directory=offers, inputs=inputs, exports=exports, prompt=prompt,
            database=None, objects=None, include_c3=True, c4_teachers="fast",
        ) == []
        assert not (inputs / "program-followups").exists()
        monkeypatch.setattr("lab_arena.collection_prices.check_teacher_catalog", lambda *args: pins.append(args))
        options = dict(collections="C3", families=["P8"], c4_teachers=",".join(programs.SMALL_C4_PAIR),
                       c4_teacher_cap_microusd=30000)
    reviewed = schedule.stage_followups(
        directory=offers,
        inputs=inputs,
        exports=exports,
        prompt=prompt,
        database=None,
        objects=None,
        max_cases=4,
        **options,
    )
    if family == "P8":
        assert pins == [(m, STANDING_ROUTES[m].tag, STANDING_ROUTES[m].revision) for m in programs.SMALL_C4_PAIR]
    if diagnostic:
        assert reviewed[0]["staged"] == []
        return
    assert len(reviewed) == 1
    assert len(reviewed[0]["staged"]) == 1
    c4_batch = reviewed[0]["staged"][0]["batch"]
    c4_raw = json.loads((offers / f"{c4_batch}.json").read_text())
    assert c4_raw["program"]["collection"] == "C4"
    assert c4_raw["program"]["source_kind"] == "funded_failure"
    if family == "P8":
        assert tuple(a["model"] for a in c4_raw["arms"]) == programs.SMALL_C4_PAIR
        assert c4_raw["budget_microusd"] == 4 * 30000
        assert c4_raw["cases"] == [programs.source_case(fake_source)]
        return
    # The hosted student’s own budget does not set a teacher’s reservation.
    assert all(a["budget_microusd"] == schedule.RECOMMENDED_CAPS_MICROUSD[a["model"]] for a in c4_raw["arms"])
    assert {a["model"] for a in c4_raw["arms"]} == {programs.CLOSE, programs.FAR}


def test_fp4_hosted_student_quarantine_in_freezer(tmp_path, monkeypatch):
    # Node runs must still reject quantized OpenRouter revisions.
    bad_node = _hosted_inkling_row("bad-node", 1, True)
    with pytest.raises(ValueError, match="approved untuned weights"):
        freeze.observation(bad_node, 256, node=True)

    # 8 hosted fp4 Inkling C3 draws on the same base case (4 pass, 4 fail),
    # plus passing frontier C1 teachers and a C4 funded_failure rescue on Inkling.
    c3_rows = [_hosted_inkling_row(f"ink-c3-{i}", i + 1, i < 4) for i in range(8)]
    teacher_pass = row("teacher-pass", freeze.FAR, 1, True)
    c4_rescue = row("c4-ink-rescue", freeze.FAR, 1, True)
    c4_rescue["experiment"]["role"] = "continuation"
    c4_rescue["experiment"]["program"].update(
        collection="C4", source_kind="funded_failure"
    )
    pair = {
        "run_id": "c4-ink-rescue",
        "scenario_id": c4_rescue["scenario_id"],
        "split": c4_rescue["split"],
        "context": c4_rescue["messages"][:2],
        "chosen": c4_rescue["messages"][2],
        "rejected": {"role": "assistant", "content": '{"plan":"wrong"}'},
        "student_model": programs.INKLING_STUDENT,
        "checkpoint_sha256": "sha256:" + "e" * 64,
        "source_sha256": "sha256:" + "f" * 64,
        "step_checks": {"same_pre_state": True},
    }

    stream_items = [(r, None, "archive-1") for r in c3_rows] + [
        (teacher_pass, None, "archive-1"),
        (c4_rescue, pair, "archive-1"),
    ]
    monkeypatch.setattr(freeze, "packs", lambda *_: iter(stream_items))

    bundle = tmp_path / "frozen"
    manifest = freeze.freeze(
        tmp_path,
        bundle,
        snapshot="1" * 64,
        student_model=programs.INKLING_STUDENT,
    )
    ac = manifest["arm_counts"]
    sc = manifest["subnet_arm_counts"]

    # Strict quarantine: ZERO fp4 hosted runs in positive student SFT, self-DPO, diagnosis, or RLOO!
    for forbidden in ("A1", "A2", "A3", "A10", "A12", "A13", "A14"):
        assert ac[forbidden]["examples"] == 0, f"{forbidden} must exclude fp4 hosted runs"

    # Safe negative/counterfactual usage: A4 (4 failed C3 draws vs teacher_pass) & A8 (1 C4 rescue) & S2 (5 total)!
    assert ac["A4"]["examples"] == 4
    assert ac["A8"]["examples"] == 1
    assert sc["S1"]["examples"] == 2  # teacher_pass + c4_rescue (both FAR teachers)
    assert sc["S2"]["examples"] == 5  # 1 C4 rescue pair + 4 teacher_pass vs failed Inkling C3 pairs
    assert sc["S3"]["examples"] == 0

    # Qwen has no hosted route, so funded_failure claiming Qwen must still fail validation.
    qwen_bad_pair = deepcopy(pair)
    qwen_bad_pair["student_model"] = programs.QWEN_STUDENT
    with pytest.raises(ValueError, match="verified node provenance"):
        freeze.validate_pair(c4_rescue, qwen_bad_pair)
