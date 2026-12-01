"""A previous native receipt lets an idle worker defer expensive private reads."""
from types import SimpleNamespace

import pytest

from lab_arena import collection_experiment as xp
from tests.lab_arena.collection_pool_worker_test import (
    PROMPT, pool_fixture, pool_raw, scripts_for, simulation,
)


def established(spec):
    case, arm, _ = spec.slots[0]
    return {
        "status": "accepted", "mode": "live", "batch_id": spec.batch_id,
        "slot": 0, "scenario_id": case["scenario_id"], "model": arm["model"], "price_microusd": 100,
        "harness_commit": xp.source_revisions(spec.raw)[0], "artifact_sha256": "sha256:" + "a" * 64,
    }


@pytest.mark.parametrize(("history", "available", "corrupt", "expected"), [
    ("none", False, False, ["native", "preview"]),
    ("wrong-slot", False, False, ["native", "preview"]),
    ("paid", False, False, ["preview"]),
    ("paid", True, False, ["preview", "native", "price", "final"]),
    ("paid", True, True, ["preview", "native"]),
    ("none", True, True, ["native"]),
])
def test_refusal_validation_and_lost_race(history, available, corrupt, expected):
    spec = xp.load_experiment(pool_raw("P10"), PROMPT)
    prior = established(spec)
    if history == "wrong-slot":
        prior["scenario_id"] = "P7-s81000"
    events = []
    def history_read(name, params):
        assert (name, params) == ("collection_batch_jobs_v1", {"p_batch": spec.batch_id})
        return [] if history == "none" else [prior]

    def native():
        events.append("native")
        if corrupt:
            raise ValueError("private experiment input digest changed")
        return ("agent", "builder"), ({}, {}, None)

    def claim(pack, revision, *, expected_model):
        if expected_model is None:
            events.append("preview")
            return {"model": prior["model"]} if available else None
        assert expected_model == prior["model"]
        events.append("final")
        return None  # Concurrent lane claimed this candidate while we validated.

    def price(model):
        assert model == prior["model"]
        events.append("price")
        return {}

    def run():
        db = SimpleNamespace(rpc=history_read)
        sources, inputs, prepare = xp.candidate_workflow(spec, db, native)
        return xp.run_experiment(
            spec=spec, sources=sources, inputs=inputs, prepare_workflow=prepare,
            intake=SimpleNamespace(claim_pool=claim), database=db,
            objects=None, transport=None, pricing=price, owner_lookup=None,
            judge_key=None, max_jobs=1, epoch=None, prompt=PROMPT,
        )
    if corrupt:
        with pytest.raises(ValueError, match="digest changed"):
            run()
    else:
        assert run() == 0
    assert events == expected


def test_native_p10_accepted_history_keeps_verified_failed_work_payable(pool_fixture):
    env = pool_fixture
    raw = pool_raw("P10", repeats=2)
    good, bad = scripts_for(env, "P10")
    spec = simulation(env, raw, [good])
    def prepare():
        return env.sources, xp.read_inputs(
            spec, env.inputs, env.sources, database=env.db, objects=env.objects, prompt=PROMPT,
        )
    sources, inputs, deferred = xp.candidate_workflow(spec, env.db, prepare)
    assert deferred is prepare
    env.scripts.append(bad)
    assert xp.run_experiment(
        spec=spec, sources=sources, inputs=inputs, prepare_workflow=deferred, intake=env.intake,
        database=env.db, objects=env.objects, transport=None, pricing=lambda model: {},
        owner_lookup=lambda _: SimpleNamespace(coldkey=env.key.ss58_address),
        judge_key=None, max_jobs=1, epoch=lambda: 123, prompt=PROMPT,
    ) == 1
    row = env.jobs[-1]
    proof = xp.pool_verified_result(env.objects, row, spec)[1]
    assert len(env.jobs) == 2 and row["status"] == "accepted" and row["price_microusd"] > 0
    assert proof["complete_verified"] and not proof["task_pass"]


def test_governed_tick_skips_git_and_private_objects_for_accepted_but_unfundable_pack(tmp_path, monkeypatch):
    """The deployed entry point used to open both pinned Git archives before the preview."""
    import argparse
    from contextlib import nullcontext
    import json
    import time
    from lab_arena import collection_chain_access, collection_governor
    from scripts import run_locked_collection as worker

    raw = pool_raw("P10")
    spec = xp.load_experiment(raw, PROMPT)
    seen = []
    def rpc(name, params):
        assert name == "collection_batch_jobs_v1" and params["p_batch"] == spec.batch_id
        return [established(spec)]

    def preview(self, experiment, agent, *, expected_model):
        assert expected_model is None and experiment.batch_id == spec.batch_id
        seen.append("preview")
        return None

    db = SimpleNamespace(rpc=rpc, close=lambda: None)
    prompt = tmp_path / "prompt.json"
    prompt.write_text(json.dumps(PROMPT))
    args = argparse.Namespace(
        prompt=prompt, offer_directory=tmp_path, experiment_inputs=tmp_path, successor_first_model=None,
        preflight=False, research_stdio=False, rejudge_ready=None, claim_pack=None, control_pack=None,
        research_case_index=None, governed_workers=True, max_jobs=1, pilot_only=False,
        champion_repo=tmp_path, poet_repo=tmp_path,
    )
    monkeypatch.setenv('LAB_ARENA_CREDENTIAL_KMS_KEY_ID', 'fixture')
    monkeypatch.setenv('LAB_ARENA_CHAIN_ENDPOINT', 'ws://fixture.local')
    monkeypatch.setenv('LAB_ARENA_COLLECTION_MODE','live')
    monkeypatch.setattr(worker, "live_finney_arena", lambda: True)
    monkeypatch.setattr(worker, "evidence_stores", lambda: (db, None))
    monkeypatch.setattr(worker, "CredentialManager", lambda **kwargs: None)
    monkeypatch.setattr(worker, "HttpxProviderTransport", lambda: SimpleNamespace(close=lambda: None))
    monkeypatch.setattr(worker, "workflow_sources", lambda *a, **kw: pytest.fail("unfundable pack reopened Git sources"))
    monkeypatch.setattr(worker, "_worker_timer_active", lambda: True)
    monkeypatch.setattr(worker.chain, "load_arena_cutover", lambda: None)
    monkeypatch.setattr(collection_chain_access, "awaiting_handshake", lambda folder: False)
    monkeypatch.setattr(collection_chain_access, "lane_chain", lambda *a: nullcontext(None))
    monkeypatch.setattr(collection_governor, "prepare_epoch", lambda *a: 123)
    monkeypatch.setattr(collection_governor.GovernedIntake, "claim_pool", preview)
    monkeypatch.setattr(worker, "poll_pool_experiments", lambda prompt, folder, db, run, **kw: run(raw, before_claim=lambda: pytest.fail("unexpected lease")))
    assert worker.governed_tick(args, 1, time.monotonic() + 30, first_poll=(100000, {spec.batch_id})) == 0
    assert seen == ["preview"]
