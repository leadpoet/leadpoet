"""Test actual process isolation, funding-aware dispatch and provider safety at the worker entry point."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import json
import os
from pathlib import Path
from types import SimpleNamespace
import time

import pytest
from lab_arena import collection_governor as gov
from lab_arena.collection_prices import CatalogError
from scripts import run_locked_collection as worker
from scripts.prepare_collection_experiment import store_private_json
from tests.lab_arena.collection_pool_worker_test import pool_raw, SMALL, EXPERT, PROMPT
from lab_arena.collection_experiment import load_experiment


def isolated_tick(args, lane, deadline):
    """Each lane waits until all four independent processes have started."""
    root = Path(args.directory)
    (root / f"lane-{lane}").write_text(str(os.getpid()))
    until = time.monotonic() + 12
    while len(list(root.glob("lane-*"))) < 4:
        if time.monotonic() > until:
            raise AssertionError("parallel processes did not overlap")
        time.sleep(0.01)
    return 1


def test_four_independent_workers_overlap_without_shared_harness_globals(tmp_path):
    assert (
        worker.run_governed_lanes(
            argparse.Namespace(max_jobs=1, directory=tmp_path),
            4,
            tick=isolated_tick,
            timer_active=lambda: True,
        )
        == 4
    )
    assert len({p.read_text() for p in tmp_path.glob("lane-*")}) == 4


def test_regression_turns_are_earned_by_completed_work_across_lanes():
    turns = []

    def tick(args, lane, deadline):
        turns.append(args.regression_turn)
        return 1

    total = worker.run_governed_lanes(
        argparse.Namespace(max_jobs=50), 4, executor=ThreadPoolExecutor(4),
        tick=tick, timer_active=lambda: True,
    )
    assert total == 200
    assert 9 <= sum(turns) <= 10
    assert not any(turns[:19])


def test_unmoved_checkout_keeps_every_lane_working():
    total = worker.run_governed_lanes(
        argparse.Namespace(max_jobs=50), 4, executor=ThreadPoolExecutor(4),
        tick=lambda args, lane, deadline: 1, timer_active=lambda: True, checkout_moved=lambda: False,
    )
    assert total == 200


def test_a_checkout_moved_mid_run_stops_refills_and_lets_running_ticks_finish(capsys):
    # A lane that already imported some modules would read the rest from the new commit.
    checks = []

    def moved():
        checks.append(True)
        return len(checks) >= 3

    total = worker.run_governed_lanes(
        argparse.Namespace(max_jobs=50), 4, executor=ThreadPoolExecutor(4),
        tick=lambda args, lane, deadline: 1, timer_active=lambda: True, checkout_moved=moved,
    )
    # The opening wave plus two refill passes of one to four lanes each; nothing after the move.
    assert len(checks) == 3 and 6 <= total <= 12
    assert json.loads(capsys.readouterr().out) == {"status": "runner_checkout_moved", "shard": None}


def test_a_lane_claims_nothing_once_its_checkout_moves(monkeypatch, tmp_path):
    prompt = tmp_path / "prompt.json"
    prompt.write_text("{}")
    args = argparse.Namespace(prompt=prompt, offer_directory=tmp_path, successor_first_model=None)
    claimed = []

    def run_options(args, parser, raw, *, before_claim, on_pool_settled, epoch_for_tick, history_database):
        before_claim()
        return 1

    db = SimpleNamespace(rpc=lambda name, _: None if name == "collection_routable_packs_v1" else 100, close=lambda: None)
    monkeypatch.setattr(worker, "evidence_stores", lambda: (db, None))
    monkeypatch.setattr(worker, "_worker_timer_active", lambda: True)
    monkeypatch.setattr(worker, "_run_options", run_options)
    monkeypatch.setattr(worker, "poll_pool_experiments",
                        lambda p, d, db, run, **kwargs: run({}, before_claim=lambda: claimed.append(1)))
    moved = [False]
    monkeypatch.setattr(worker.runtime_version, "checkout_moved", lambda: moved[0])
    assert worker.governed_tick(args, 0, time.monotonic() + 5) == 1 and claimed == [1]
    moved[0] = True
    # A confirmed empty turn: the lane drains without claiming and is not counted as an ambiguous stop.
    assert worker.governed_tick(args, 0, time.monotonic() + 5) == 0 and claimed == [1]


@pytest.mark.parametrize("ambiguous", [True, False])
def test_only_confirmed_empty_regression_turns_are_refunded(ambiguous):
    checks = []

    def tick(args, lane, deadline):
        if args.regression_turn:
            checks.append(lane)
            if len(checks) == 1:
                if ambiguous:
                    raise IOError("unknown claim")
                return 0
        return 1

    def burst():
        return worker.run_governed_lanes(
            argparse.Namespace(max_jobs=8), 4, executor=ThreadPoolExecutor(1),
            tick=tick, timer_active=lambda: True,
        )

    if ambiguous:
        with pytest.raises(RuntimeError, match="unconfirmed operation"):
            burst()
        assert len(checks) == 1
    else:
        assert burst() == 32
        assert len(checks) == 2


def test_only_healthy_lanes_continue_after_ambiguous_claim_and_refill_empty_lane():
    seen = []

    def tick(args, lane, deadline):
        seen.append(lane)
        if lane == 0:
            raise IOError("unknown claim")
        if lane == 1 and seen.count(1) == 1:
            return 0
        return 1

    with pytest.raises(RuntimeError, match="unconfirmed operation"):
        worker.run_governed_lanes(
            argparse.Namespace(max_jobs=4),
            4,
            executor=ThreadPoolExecutor(max_workers=4),
            tick=tick,
            timer_active=lambda: True,
        )
    assert seen.count(0) == 1 and all(seen.count(i) >= 4 for i in (1, 2, 3))


def tick_with_unconfirmed_read(args, lane, deadline):
    from lab_arena.collection_intake import register_signatures
    from lab_arena.store import ArenaStoreUnavailable

    register_signatures()
    with (Path(args.directory) / f"lane-{lane}").open("a") as calls:
        calls.write("tick\n")
    if lane == 0:
        raise ArenaStoreUnavailable(
            "private response body", operation="rpc",
            resource="collection_governed_claim_v1", transport_error="ReadTimeout",
        )
    return 1


def test_stopped_lane_retains_safe_database_evidence_without_restarting_it(capsys, monkeypatch, tmp_path):
    from lab_arena.store import FUNCTION_SIGNATURES

    monkeypatch.delitem(FUNCTION_SIGNATURES, "collection_governed_claim_v1", raising=False)
    with pytest.raises(RuntimeError, match="unconfirmed operation"):
        worker.run_governed_lanes(
            argparse.Namespace(max_jobs=1, directory=tmp_path), 4,
            tick=tick_with_unconfirmed_read, timer_active=lambda: True,
        )
    assert all((tmp_path / f"lane-{i}").read_text() == "tick\n" for i in range(4))
    assert json.loads(capsys.readouterr().err) == {
        "lane": 0, "status": "lane_stopped", "reason": "ArenaStoreUnavailable",
        "operation": "rpc", "resource": "collection_governed_claim_v1",
        "transport_error": "ReadTimeout",
    }


def test_tick_uses_only_a_confirmed_terminal_failure_for_further_work(
    monkeypatch, tmp_path
):
    prompt = tmp_path / "prompt.json"
    prompt.write_text("{}")
    args = argparse.Namespace(
        prompt=prompt, offer_directory=tmp_path, successor_first_model=None
    )
    seen = []

    def run_options(args, parser, raw, *, before_claim, on_pool_settled, epoch_for_tick, history_database):
        before_claim()
        if raw.get("confirmed"):
            on_pool_settled("failed")
        raise RuntimeError("experiment interrupted")

    db = SimpleNamespace(rpc=lambda name, _: None if name == "collection_routable_packs_v1" else 100, close=lambda: None)
    monkeypatch.setattr(worker, "evidence_stores", lambda: (db, None))
    monkeypatch.setattr(worker, "_worker_timer_active", lambda: True)
    monkeypatch.setattr(worker, "_run_options", run_options)
    confirmed = [True, False]

    def tick(p, d, db, run, **kwargs):
        return run(
            {"confirmed": confirmed.pop(0)}, before_claim=lambda: seen.append("claimed")
        )

    monkeypatch.setattr(worker, "poll_pool_experiments", tick)
    assert worker.governed_tick(args, 0, time.monotonic() + 5) == 1
    with pytest.raises(RuntimeError, match="interrupted"):
        worker.governed_tick(args, 0, time.monotonic() + 5)
    assert seen == ["claimed", "claimed"]
    monkeypatch.setattr(worker, "_worker_timer_active", lambda: False)
    confirmed.append(True)
    assert worker.governed_tick(args, 0, time.monotonic() + 5) == 0 and len(seen) == 2


@pytest.mark.parametrize("close_before_claim", [False, True])
def test_governed_lane_drains_without_scanning_or_recording_a_claim(
    tmp_path, monkeypatch, close_before_claim
):
    prompt = tmp_path / "prompt.json"
    prompt.write_text(json.dumps(PROMPT))
    offers = tmp_path / "offers"
    for family in ("P7", "P9"):
        raw = pool_raw(family=family, repeats=1)
        pack = load_experiment(raw, PROMPT)
        store_private_json(offers / (pack.batch_id + ".json"), raw)
    states = []

    def rpc(name, params):
        if name == "collection_routable_packs_v1":
            return None
        if name == "collection_pool_fundable_v1":
            return 100000
        assert name == "collection_pool_pack_state_v1"
        states.append(params["p_batch"])
        return "open"

    flags = iter([True, False] if close_before_claim else [False])
    monkeypatch.setattr(worker, "_worker_timer_active", lambda: next(flags, False))
    database = SimpleNamespace(rpc=rpc, close=lambda: None)
    monkeypatch.setattr(worker, "evidence_stores", lambda: (database, None))

    def no_claim(args, parser, raw, *, before_claim, **kwargs):
        before_claim()
        pytest.fail("new lease after the lane began draining")

    monkeypatch.setattr(worker, "_run_options", no_claim)
    args = argparse.Namespace(prompt=prompt, offer_directory=offers, successor_first_model=None)
    assert worker.governed_tick(args, 1, time.monotonic() + 30) == 0
    assert len(states) == 1
    assert not (offers / ".last-pool-program-1").exists()


def test_catalog_hold_rechecks_another_model_in_the_same_frozen_program(tmp_path):
    raw = pool_raw(repeats=1)
    raw["arms"].append(dict(raw["arms"][0], id="expert", model=EXPERT))
    raw["routes"][EXPERT] = "coreweave/fp8"
    raw.update(max_slots=2, budget_microusd=200000)
    pack = load_experiment(raw, PROMPT)
    store_private_json(tmp_path / (pack.batch_id + ".json"), raw)
    seen = []
    db = SimpleNamespace(rpc=lambda *a: "open")

    def run(pack, *, before_claim):
        if not seen:
            seen.append(SMALL)
            raise gov.HeldRoute(
                SMALL, CatalogError("strict_retention_unavailable", "fixture")
            )
        before_claim()
        seen.append(EXPERT)
        return 1

    assert (
        worker.poll_pool_experiments(PROMPT, tmp_path, db, run, lane=1, fundable=100000)
        == 1
    )
    assert seen == [SMALL, EXPERT]
    seen.clear()
    assert (
        worker.poll_pool_experiments(PROMPT, tmp_path, db, run, lane=1, fundable=99999)
        == 0
        and not seen
    )
    assert (tmp_path / ".last-pool-program-1").is_file()


def test_epoch_source_is_native_or_cached_and_refuses_missing_measurement(monkeypatch):
    head = gov.chain.BlockRef(number=905, hash="0x" + "dc" * 32)
    boundary_hash = "0x" + "ab" * 32

    def finalized_block_hash(number, **kwargs):
        assert number == 900 and kwargs["head"] == head
        return boundary_hash

    graph = SimpleNamespace(finalized_block_hash=finalized_block_hash)
    snap = SimpleNamespace(current_block=head.number, block_hash=head.hash,
                           last_epoch_block=900, settlement_epoch_id=lambda cut: 199)

    def finalized_snapshot(client, *, batch_storage=False):
        assert client is graph and batch_storage
        return snap

    monkeypatch.setattr(gov.chain, "finalized_epoch_snapshot", finalized_snapshot)
    values = []

    def rpc(op, params):
        if op == "collection_epoch_chain_values_v1":
            return None
        assert op == "collection_epoch_capacity_v1"
        assert params["p_epoch"] == 199 and params["p_boundary"] == 900
        assert params["p_hash"] == boundary_hash
        if params["p_valuation"] is not None:
            values.append(params["p_valuation"])
        return bool(values)

    db = SimpleNamespace(rpc=rpc)
    cost = lambda g, b: {"block": b}
    assert gov.prepare_epoch(graph, None, db, nullcontext, value=cost) == 199
    assert (
        gov.prepare_epoch(
            graph,
            None,
            db,
            nullcontext,
            value=lambda *a: pytest.fail("duplicate oracle access"),
        )
        == 199
    )
    assert values == [{"block": 900}]
    with pytest.raises(ValueError, match="no measured"):
        gov.prepare_epoch(
            graph, None, SimpleNamespace(rpc=lambda op, _: None if op == "collection_epoch_chain_values_v1" else False), nullcontext, value=cost
        )


def test_release_template_enables_only_governed_service_and_30_second_backoff():
    repo = Path(__file__).resolve().parents[2] / "deploy"
    assert (
        "--governed-workers --productive-burst"
        in (repo / "leadpoet-collection-paid.conf").read_text()
    )
    timer = (repo / "leadpoet-collection-paid-timer.conf").read_text()
    # Clearing a systemd monotonic trigger also clears the inherited boot trigger.
    paid_triggers = timer.split("OnUnitInactiveSec=\n", 1)[-1].splitlines()
    assert "OnActiveSec=30s" in paid_triggers and "OnUnitInactiveSec=30s" in paid_triggers
    assert (
        "OnUnitInactiveSec=\nOnUnitInactiveSec=30s" in timer
        and "AccuracySec=1s" in timer
    )
    assert (
        "OnUnitInactiveSec=5min"
        in (repo / "leadpoet-collection-pilot.timer").read_text()
    )


def test_catalog_and_provider_retry_after_extend_only_one_pinned_route(monkeypatch):
    sent = []
    db = SimpleNamespace(rpc=lambda op, args: sent.append((op, args)))
    client = gov.GovernedIntake(db, None, 200, {EXPERT: "coreweave/fp8"}, lambda: 200)
    err = CatalogError("provider_catalog_throttled", "private")
    monkeypatch.setattr(
        gov, "endpoint_prices", lambda *a, **k: (_ for _ in ()).throw(err)
    )
    with pytest.raises(gov.HeldRoute) as caught:
        client.prices(EXPERT)
    assert caught.value.model == EXPERT and caught.value.cause is err
    client.respect_retry_after(EXPERT, "125")
    client.respect_retry_after(EXPERT, "not a delay")
    assert sent == [
        (
            "collection_route_backoff_v1",
            {"p_model": EXPERT, "p_route": "coreweave/fp8", "p_wait": v},
        )
        for v in [0, 125]
    ]


def test_shard_start_coalesces_funding_before_the_global_claim_lock(tmp_path, monkeypatch):
    cfg = tmp_path / "prompt.json"
    cfg.write_text("{}")
    batch = "pool-" + "a" * 64
    calls, starts = [], []

    def rpc(name, params):
        calls.append(name)
        if name == "collection_worker_funding_v1":
            time.sleep(0.1)  # Siblings overlap while this RPC runs lease cleanup.
            return 123
        return {"collection_pool_active_v1": True, "collection_worker_lanes_v1": 256,
                "collection_routable_packs_v1": [batch],
                "collection_auto_refill_v1": {"status": "covered"}}[name]

    monkeypatch.setattr(worker, "evidence_stores", lambda: (SimpleNamespace(rpc=rpc), None))
    monkeypatch.setattr(worker, "_fundable_program", lambda *args: True)
    monkeypatch.setattr(worker, "run_governed_lanes",
                        lambda args, tier, **kw: starts.append((args.worker_shard, tier, kw["first_poll"])))

    def start(shard):
        return worker.main(["--batch", str(cfg), "--prompt", str(cfg),
                            "--offer-directory", str(tmp_path), "--worker-shard", str(shard),
                            "--governed-workers", "--productive-burst", "--max-jobs", "2"])

    with ThreadPoolExecutor(8) as pool:
        assert list(pool.map(start, range(8))) == [0] * 8
    assert sorted(starts) == [(s, 256, (123, {batch})) for s in range(8)]
    assert calls.count("collection_pool_active_v1") == calls.count("collection_worker_lanes_v1") == 8
    assert calls.count("collection_worker_funding_v1") == 1
    assert calls.count("collection_routable_packs_v1") == 1
    assert calls.count("collection_auto_refill_v1") == 1  # One host-wide visit per minute.

    # A newly announced cooldown overrides a fresh positive hint. At expiry
    # still sweep expired leases, but do not query pack state or routes.
    store_private_json(tmp_path / ".chain-admission" / "retry-at.json", {"until": time.time() + 300})
    assert start(0) == 0
    path = tmp_path / ".shard-startup" / "selection.json"
    os.utime(path, (time.time() - 6, time.time() - 6))
    monkeypatch.setattr(worker, "_fundable_program", lambda *args: pytest.fail("scanned while cooling"))
    assert start(1) == 0
    assert len(starts) == 8
    assert calls.count("collection_worker_funding_v1") == 2
    assert calls.count("collection_routable_packs_v1") == 1


def test_empty_funding_never_runs_providers_or_processes(tmp_path, monkeypatch):
    cfg = tmp_path / "prompt.json"
    cfg.write_text("{}")
    spec = pool_raw(repeats=1)
    path = tmp_path / (load_experiment(spec, PROMPT).batch_id + ".json")
    store_private_json(path, spec)
    seen = []

    def rpc(op, params):
        seen.append(op)
        if op == "collection_pool_active_v1":
            return True
        if op == "collection_worker_funding_v1":
            return 99999
        pytest.fail("unfunded worker tried to read additional services")

    monkeypatch.setattr(
        worker, "evidence_stores", lambda: (SimpleNamespace(rpc=rpc), None)
    )
    monkeypatch.setattr(
        worker,
        "run_governed_lanes",
        lambda *a: pytest.fail("started a worker without signed capacity"),
    )
    assert (
        worker.main(
            [
                "--batch",
                str(cfg),
                "--prompt",
                str(cfg),
                "--offer-directory",
                str(tmp_path),
                "--productive-burst",
                "--max-jobs",
                "64",
                "--governed-workers",
            ]
        )
        == 0
    )
    assert seen == ["collection_pool_active_v1", "collection_worker_funding_v1"]


def test_fundable_program_skips_completed_finite_and_running_packs(tmp_path):
    from types import SimpleNamespace
    spec = pool_raw(repeats=1)
    spec.pop("successor_seeds")
    name = load_experiment(spec, PROMPT).batch_id
    store_private_json(tmp_path / (name+".json"), spec)
    states = []
    def db(state):
        def rpc(name, args):
            assert name == "collection_pool_pack_state_v1" and args["p_slots"] == 1
            states.append(state)
            return state
        return SimpleNamespace(rpc=rpc)
    assert not worker._fundable_program(tmp_path,db("open"),0)
    assert not states
    assert not worker._fundable_program(tmp_path,db("complete"),100000)
    assert not worker._fundable_program(tmp_path,db("running"),100000)
    assert worker._fundable_program(tmp_path,db("open"),100000)


def test_retired_programs_sit_out_before_any_native_claim(tmp_path, monkeypatch):
    from lab_arena import collection_programs as programs
    from scripts.collection_program_schedule import _pack

    old = _pack(programs.program("C1", "P9", "base"), [{"scenario_id": "P9-s10000000"}],
                programs.TEACHERS, dict.fromkeys(programs.TEACHERS, 100000))
    spec = load_experiment(old, PROMPT)
    store_private_json(tmp_path / (spec.batch_id + ".json"), old)
    monkeypatch.setattr(programs, "is_retired_program", lambda doc: doc == old["program"], raising=False)
    no_lease = SimpleNamespace(rpc=lambda *args: pytest.fail("retired program touched the lease allocator"))
    assert worker._fundable_program(tmp_path, no_lease, 100000) is False
    assert worker.poll_pool_experiments(PROMPT, tmp_path, no_lease, lambda *a, **k: pytest.fail("paid"),
                                        lane=1, fundable=100000) == 0


def test_new_producer_does_not_buy_a_second_slot_under_the_old_identity():
    from scripts.collection_program_schedule import slot_keys
    from copy import deepcopy

    a = pool_raw()
    a["program"] = {"registry_sha256": "sha256:" + "1" * 64}
    revised = deepcopy(a)
    revised["program"]["registry_sha256"] = "sha256:" + "2" * 64
    assert set(slot_keys(revised)).isdisjoint(slot_keys(a))
    changed_price = deepcopy(revised)
    changed_price["arms"][0]["budget_microusd"] += 1
    assert set(slot_keys(changed_price)) == set(slot_keys(revised))


def test_a_standing_route_cooldown_cannot_hide_a_different_frozen_eval_endpoint():
    from lab_arena import ranked_campaign as ranked
    from lab_arena.collection_intake import STANDING_ROUTES

    assert STANDING_ROUTES[ranked.MINI].tag != ranked.ALL_ROUTES[ranked.MINI]
    def rpc(name, params):
        assert name == "collection_routable_packs_v1"
        routes = params["p_single_routes"]
        # Mini training is pinned to FP4, whereas its evaluation uses Flex.
        assert ranked.MINI not in routes
        assert routes and all(arm.get(model, route) == route
                              for arm in ranked.EVALUATION_ROUTE_SETS for model, route in routes.items())
        return []

    assert worker._selected_packs(SimpleNamespace(rpc=rpc)) == set()


def test_finite_selection_skips_other_pack_preflights(tmp_path):
    specs = []
    for family in ("P7", "P8"):
        raw = pool_raw(family=family, repeats=1)
        raw.pop("successor_seeds")
        spec = load_experiment(raw, PROMPT)
        store_private_json(tmp_path / (spec.batch_id + ".json"), raw)
        specs.append(spec)
    selected = specs[-1]
    checked = []
    called = []
    def rpc(name, params):
        assert name == "collection_pool_pack_state_v1"
        checked.append(params["p_batch"])
        return "open"
    def run(raw, *, before_claim):
        called.append(load_experiment(raw, PROMPT).batch_id)
        return 1
    assert worker.poll_pool_experiments(PROMPT,tmp_path,SimpleNamespace(rpc=rpc),run,
                                       lane=0,selected={selected.batch_id}) == 1
    assert checked == called == [selected.batch_id]


@pytest.mark.parametrize("when", ["funding", "pack_state", "preview", "after_claim"])
def test_store_outage_only_defers_before_a_paid_claim(monkeypatch, tmp_path, when):
    from lab_arena.store import ArenaStoreUnavailable
    raw = pool_raw(family="P7", repeats=1)
    pack = load_experiment(raw, PROMPT)
    offers = tmp_path / "offers"
    store_private_json(offers / (pack.batch_id + ".json"), raw)
    prompt = tmp_path / "prompt.json"
    prompt.write_text(json.dumps(PROMPT))
    args = argparse.Namespace(prompt=prompt, offer_directory=offers, successor_first_model=None)
    ids = []
    def rpc(name, params):
        if name == "collection_pool_fundable_v1":
            if when == "funding":
                raise ArenaStoreUnavailable("unavailable read")
            return 1_000_000
        if name == "collection_routable_packs_v1":
            return [pack.batch_id]
        assert name == "collection_pool_pack_state_v1"
        if when == "pack_state":
            raise ArenaStoreUnavailable("unavailable read")
        return "open"
    monkeypatch.setattr(worker, "evidence_stores", lambda: (SimpleNamespace(rpc=rpc, close=lambda: None), None))
    monkeypatch.setattr(worker, "_worker_timer_active", lambda: True)
    def run(args, parser, raw, *, before_claim, **kwargs):
        if when == "after_claim":
            before_claim()
            ids.append("attempted")
        raise ArenaStoreUnavailable("connection lost")
    monkeypatch.setattr(worker, "_run_options", run)
    deadline = time.monotonic()+30
    if when == "after_claim":
        with pytest.raises(ArenaStoreUnavailable):
            worker.governed_tick(args, 0, deadline)
        assert ids == ["attempted"]
    else:
        assert worker.governed_tick(args, 0, deadline) == 0
        assert not ids


@pytest.mark.parametrize("first", ["rollback", "lost_response", "upstream_timeout", "settlement"])
def test_paid_lane_defers_only_a_proven_uncommitted_claim(first, tmp_path):
    import httpx
    from lab_arena.collection_intake import register_signatures
    from lab_arena.store import ArenaStoreUnavailable, PostgrestTransport

    register_signatures()
    raw = pool_raw(family="P7", repeats=1)
    pack = load_experiment(raw, PROMPT)
    store_private_json(tmp_path / (pack.batch_id + ".json"), raw)
    posts = []
    leases = []

    def handler(request):
        posts.append(request.content)
        if len(posts) == 1 and first in {"lost_response", "upstream_timeout"}:
            # The first request could have committed before the response was lost.
            leases.append(request.content)
            if first == "upstream_timeout":
                return httpx.Response(504)
            raise httpx.ReadTimeout("response lost", request=request)
        return httpx.Response(500, json={"code": "55P03", "message": "lock timeout"})

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        api = PostgrestTransport("https://example.invalid", service_key="sb_secret_test", http_client=client)

        def run(raw, *, before_claim):
            before_claim()
            rpc = "collection_record_call_v1" if first == "settlement" else "collection_governed_claim_v1"
            return api.rpc(rpc, {"p_job": "same-job"})

        def poll():
            return worker.poll_pool_experiments(PROMPT, tmp_path, SimpleNamespace(rpc=lambda *args: "open"), run, lane=1)

        if first == "rollback":
            assert poll() == 0
        else:
            with pytest.raises(ArenaStoreUnavailable):
                poll()
    assert len(posts) == (2 if first in {"lost_response", "upstream_timeout"} else 1)
    assert len(set(posts)) == 1
    assert len(leases) == int(first in {"lost_response", "upstream_timeout"})


def test_all_preclaim_deferred_ticks_return_to_service_timer_without_retry():
    calls = []
    def tick(args, lane, deadline):
        calls.append(lane)
        return 0
    assert worker.run_governed_lanes(argparse.Namespace(max_jobs=64), 4, executor=ThreadPoolExecutor(4),
                                     tick=tick, timer_active=lambda: True) == 0
    assert sorted(calls) == list(range(4))


def test_durable_read_errors_still_stop_lane_and_diagnostics_do_not_expose_payloads(capsys):
    from lab_arena.store import ArenaStoreError
    from lab_arena.collection_intake import register_signatures
    register_signatures()
    args=dict(operation="rpc", resource="collection_pool_fundable_v1")
    assert not worker._defer_unavailable_preclaim(ArenaStoreError("private text",http_status=403,**args),1)
    assert worker._defer_unavailable_preclaim(ArenaStoreError("private text",http_status=504,**args),1)
    message=json.loads(capsys.readouterr().err)
    assert message["status"]=="preclaim_store_unavailable" and message["http_status"]==504
    assert "private text" not in str(message)


def test_registered_selection_reads_and_validates_only_its_named_immutable_manifests(tmp_path, monkeypatch):
    from lab_arena import collection_programs as programs
    from scripts import collection_review
    from scripts.collection_program_schedule import _pack

    files = []
    for n in range(4):
        raw = _pack(programs.program("C1", "P7", "base"),
                    [{"scenario_id": f"P7-s{10_000_000 + n}"}], programs.TEACHERS,
                    dict.fromkeys(programs.TEACHERS, 100000))
        batch = load_experiment(raw, PROMPT).batch_id
        dest = tmp_path / (batch + ".json")
        store_private_json(dest, raw)
        files.append((batch, dest, raw))
    chosen, path, original = files[2]
    def unexpected_scan(*args, **kwargs):
        pytest.fail("a finite selection must not enumerate the whole offer directory")

    monkeypatch.setattr(type(tmp_path), "glob", unexpected_scan)
    opens = []
    native = collection_review.read_file
    def read(p, *args, **kwargs):
        opens.append(p)
        return native(p, *args, **kwargs)
    monkeypatch.setattr(collection_review, "read_file", read)
    calls = []
    def run(raw, *, before_claim):
        calls.append(raw)
        return 1
    db = SimpleNamespace(rpc=lambda name, params: "open")
    assert worker.poll_pool_experiments(PROMPT, tmp_path, db, run, lane=2, selected={chosen}) == 1
    assert calls == [original] and opens == [path]
    path.write_bytes(files[0][1].read_bytes())
    with pytest.raises(ValueError):
        worker.poll_pool_experiments(PROMPT, tmp_path, db, run, lane=2, selected={chosen})
    assert calls == [original]


def test_finite_selection_with_evaluation_packs_does_not_scan_offer_directory(tmp_path, monkeypatch):
    from lab_arena import collection_gtm_workflows, collection_icp_fit, collection_ranked_spec
    from lead_order_vault import icp_fit
    from scripts import collection_review

    eval_packs = [
        collection_ranked_spec.plan(gate0=True)[0],
        icp_fit.manifest(),
        collection_icp_fit.frontier_manifest(),
        collection_gtm_workflows.manifest(roster="gate0"),
    ]
    selected = set()
    for raw in eval_packs:
        batch = load_experiment(raw, PROMPT).batch_id
        store_private_json(tmp_path / (batch + ".json"), raw)
        selected.add(batch)

    def unexpected_scan(*args, **kwargs):
        pytest.fail("a finite evaluation selection must not enumerate the whole offer directory")

    monkeypatch.setattr(type(tmp_path), "glob", unexpected_scan)
    opens = []
    native = collection_review.read_file
    monkeypatch.setattr(collection_review, "read_file", lambda p, *a, **k: (opens.append(p), native(p, *a, **k))[1])
    calls = []
    db = SimpleNamespace(rpc=lambda name, params: "open")
    assert worker.poll_pool_experiments(PROMPT, tmp_path, db, lambda raw, *, before_claim: (calls.append(raw), 1)[1],
                                        lane=0, selected=selected) == 1
    assert len(calls) == 1 and len(opens) == len(selected)


@pytest.mark.parametrize("absence", ["missing", "corrupt", "wrong_object", "invalid_series", "invalid_correction"])
def test_unavailable_selected_offer_does_not_expand_a_finite_scan(tmp_path, monkeypatch, capsys, absence):
    from lab_arena import collection_p_panel_spec as panels

    raw, eligible, _ = panels.plan("sol_openai_p10")
    missing = panels.batch_id("serving_kimi_p10_r3")
    store_private_json(tmp_path / (eligible + ".json"), raw)
    if absence != "missing":
        broken = tmp_path / (missing + ".json")
        broken.write_bytes({
            "corrupt": b"invalid private offer",
            "wrong_object": b'{"unexpected":true}',
            "invalid_series": b'{"successor_seeds":true}',
            "invalid_correction": b'{"auto_from_program":"invalid private offer"}',
        }[absence])
        broken.chmod(0o600)

    def no_scan(*args, **kwargs):
        pytest.fail("an unavailable selection must not trigger a full directory scan")

    monkeypatch.setattr(Path, "glob", no_scan)
    calls = []
    db = SimpleNamespace(rpc=lambda name, params: "open")

    def run(offer, *, before_claim):
        calls.append(offer)
        return 1

    assert worker.poll_pool_experiments(PROMPT, tmp_path, db, run, lane=1, selected={missing, eligible}) == 1
    assert calls == [raw]
    event = json.loads(capsys.readouterr().err)
    assert event["status"] == "pool_unavailable" and event["batch"] == missing
    assert "private offer" not in str(event)
    with pytest.raises(ValueError, match="active standing pool"):
        worker.poll_pool_experiments(PROMPT, tmp_path, db, run, lane=1, selected={missing})
    assert calls == [raw]


def test_old_selected_series_member_cannot_skip_an_unselected_newer_peer(tmp_path):
    from copy import deepcopy
    older = pool_raw(family="P7", repeats=1)
    newer = deepcopy(older)
    seed = int(older["cases"][0]["scenario_id"].split("-s")[1])
    for i, case in enumerate(newer["cases"]):
        case["scenario_id"] = f"P7-s{seed + len(older['cases']) + i}"
    old_id = load_experiment(older, PROMPT).batch_id
    for raw in (older, newer):
        spec = load_experiment(raw, PROMPT)
        store_private_json(tmp_path / (spec.batch_id + ".json"), raw)
    def unexpected(*args, **kwargs):
        pytest.fail("superseded selection reached the allocator")
    assert worker.poll_pool_experiments(PROMPT, tmp_path, SimpleNamespace(rpc=unexpected),
                                       unexpected, lane=0, selected={old_id}) == 0


@pytest.mark.parametrize("shard_args", [[], ["--worker-shard", "0"]])
def test_paid_burst_refreshes_finite_routing_hint_once_for_refilled_lanes(tmp_path, monkeypatch, shard_args):
    prompt = tmp_path / "prompt.json"
    prompt.write_text(json.dumps(PROMPT))
    raw = pool_raw(repeats=1)
    batch = load_experiment(raw, PROMPT).batch_id
    store_private_json(tmp_path / (batch + ".json"), raw)
    later = "pool-" + "f" * 64
    calls = []
    routed = []
    already_selected = False

    def rpc(name, params):
        nonlocal already_selected
        calls.append(name)
        if name == "collection_routable_packs_v1":
            result = [later] if already_selected else [batch]
            already_selected = True
            return result
        return {
            "collection_pool_active_v1": True,
            "collection_worker_funding_v1": 10_000_000,
            "collection_pool_fundable_v1": 1_000_000,
            "collection_pool_pack_state_v1": "open",
            "collection_worker_lanes_v1": 4,
            "collection_auto_refill_v1": {"status": "covered"},
        }[name]

    def record_poll(prompt, directory, db, run, *, lane, fundable, selected, **kwargs):
        routed.append((lane, fundable, selected))
        return 1

    run_lanes = worker.run_governed_lanes

    def local_lanes(*args, **kwargs):
        return run_lanes(
            *args, **kwargs, executor=ThreadPoolExecutor(4), timer_active=lambda: True
        )

    db = SimpleNamespace(rpc=rpc, close=lambda: None)
    monkeypatch.setattr(worker, "evidence_stores", lambda: (db, None))
    monkeypatch.setattr(worker, "poll_pool_experiments", record_poll)
    monkeypatch.setattr(worker, "run_governed_lanes", local_lanes)
    assert (
        worker.main(
            [
                "--batch",
                str(prompt),
                "--prompt",
                str(prompt),
                "--offer-directory",
                str(tmp_path),
                "--productive-burst",
                "--max-jobs",
                "2",
                "--governed-workers",
                *shard_args,
            ]
        )
        == 0
    )
    for lane in range(4):
        assert [(room, packs) for i, room, packs in routed if i == lane] == [
            (10_000_000, {batch}),
            (1_000_000, {later}),
        ]
    assert (tmp_path / ".shard-refill" / "selection.json").is_file() == bool(shard_args)
    assert calls.count("collection_worker_funding_v1") == 1
    assert calls.count("collection_pool_fundable_v1") == 1
    assert calls.count("collection_routable_packs_v1") == 2
    assert calls.count("collection_auto_refill_v1") == bool(shard_args)


def test_refill_hint_expires_and_does_not_reuse_authority_after_a_failed_read(monkeypatch):
    from lab_arena.store import ArenaStoreUnavailable

    timestamp = [0.]
    responses = iter([(10, {"a"}), ArenaStoreUnavailable(
        "unavailable", operation="rpc", resource="collection_routable_packs_v1",
        transport_error="ReadTimeout"), (9, None), (5, {"b"})])
    def read(_):
        response = next(responses)
        if isinstance(response, Exception):
            raise response
        return response
    monkeypatch.setattr(worker, "_pool_poll", read)
    poll = worker._finite_refill_poll(None, clock=lambda: timestamp[0])
    assert poll() == (10, {"a"})
    timestamp[0] = 4.9
    assert poll() == (10, {"a"})
    timestamp[0] = 5.
    assert poll() == (0, set())
    assert poll() == (0, set())
    timestamp[0] = 10.
    assert poll() == (0, set())
    timestamp[0] = 15.
    assert poll() == (5, {"b"})


def test_gateway_shards_partition_the_approved_global_tier():
    for tier in (4, 16, 40, 66, 128, 256, 512):
        partitions = [worker.governed_lane_ids(tier, shard) for shard in range(16)]
        assert all(len(part) <= 32 for part in partitions)
        assert [lane for part in partitions for lane in part] == list(range(tier))
    assert list(worker.governed_lane_ids(40, None)) == list(range(40))
    with pytest.raises(ValueError, match="shard"):
        worker.governed_lane_ids(128, None)
    for invalid in (-1, 16, True):
        with pytest.raises(ValueError, match="shard"):
            worker.governed_lane_ids(40, invalid)


def test_refill_and_drain_use_global_lane_ids_in_each_shard():
    seen = []

    def tick(args, lane, deadline):
        assert args.funded_worker_lanes == 66
        seen.append(lane)
        return 1

    args = argparse.Namespace(max_jobs=4, worker_shard=2)
    with ThreadPoolExecutor(2) as executor:
        assert worker.run_governed_lanes(args, 66, executor=executor, tick=tick,
                                         timer_active=lambda: True) == 8
    assert sorted(seen) == [64] * 4 + [65] * 4
    seen.clear()
    with ThreadPoolExecutor(2) as executor:
        assert worker.run_governed_lanes(args, 66, executor=executor, tick=tick,
                                         timer_active=lambda: False) == 0
    assert not seen


def test_unassigned_shard_does_not_poll_funding_or_launch_children(tmp_path, monkeypatch):
    cfg = tmp_path / "batch.json"
    cfg.write_text("{}")
    seen = []

    def rpc(name, values):
        seen.append(name)
        return {"collection_pool_active_v1": True, "collection_worker_lanes_v1": 40}[name]

    monkeypatch.setattr(worker, "evidence_stores", lambda: (SimpleNamespace(rpc=rpc), None))
    assert worker.main(["--batch", str(cfg), "--prompt", str(cfg), "--offer-directory", str(tmp_path),
                        "--productive-burst", "--governed-workers", "--worker-shard", "2"]) == 0
    assert seen == ["collection_pool_active_v1", "collection_worker_lanes_v1"]


def test_finite_lane_refreshes_a_stale_scan_and_resumes_without_starving_later_packs(tmp_path):
    batches = set()
    for i in range(20):
        raw = pool_raw(family="P7", repeats=1)
        raw.pop("successor_seeds")
        raw["id"] = f"rotating-{i}"
        spec = load_experiment(raw, PROMPT)
        store_private_json(tmp_path / (spec.batch_id + ".json"), raw)
        batches.add(spec.batch_id)
    seen = []
    database = SimpleNamespace(rpc=lambda name, params: "open")

    def empty(raw, *, before_claim):
        seen.append(load_experiment(raw, PROMPT).batch_id)
        return 0

    def scan(selected):
        return worker.poll_pool_experiments(PROMPT, tmp_path, database, empty, lane=0, selected=selected)

    assert scan(batches) == 0
    assert len(seen) == 8
    assert scan(batches) == 0
    assert len(set(seen)) == 16
    # A new hint supersedes the expired window even when the old cursor is absent.
    remaining = batches - set(seen)
    assert scan(remaining) == 0
    assert set(seen) == batches


def test_removed_finite_cursor_resumes_past_churning_candidates(tmp_path):
    batches = {}
    for i in range(18):
        raw = pool_raw(family="P7", repeats=1)
        raw.pop("successor_seeds")
        raw["id"] = f"churn-{i}"
        batch = load_experiment(raw, PROMPT).batch_id
        store_private_json(tmp_path / (batch + ".json"), raw)
        batches[raw["id"]] = batch
    ordered = sorted(batches.values())
    earlier = set(ordered[:7])
    alternating = ordered[7:9]
    tail = ordered[9]
    later = set(ordered[9:])
    database = SimpleNamespace(rpc=lambda name, params: "open")
    claims = []

    def run(raw, *, before_claim):
        batch = batches[raw["id"]]
        attempted.append(batch)
        assert batch in selected
        if batch in earlier:
            return 0  # These previews lost their available funding to another lane.
        before_claim()
        claims.append(batch)
        return 1

    for cycle in range(8):
        # One pack becomes eligible as its peer disappears between funding hints.
        selected = earlier | {alternating[cycle % 2]} | later
        attempted = []
        assert worker.poll_pool_experiments(PROMPT, tmp_path, database, run, lane=0, selected=selected) == 1
        assert len(attempted) == len(set(attempted)) <= 8
        if tail in claims:
            break
    assert claims == [*alternating, tail]

    # A removed cursor beyond the final group wraps to the first eligible group.
    (tmp_path / ".last-pool-program-2").write_text(ordered[-1])
    (tmp_path / ".last-pool-program-2").chmod(0o600)
    selected = set(alternating) | {tail}
    attempted = []
    assert worker.poll_pool_experiments(PROMPT, tmp_path, database, run, lane=2, selected=selected) == 1
    assert attempted == [alternating[0]]


def test_even_sized_finite_selection_spreads_the_first_preview_across_lanes(tmp_path):
    batches = set()
    for i in range(16):
        raw = pool_raw(family="P7", repeats=1)
        raw.pop("successor_seeds")
        raw["id"] = f"spread-{i}"
        spec = load_experiment(raw, PROMPT)
        store_private_json(tmp_path / (spec.batch_id + ".json"), raw)
        batches.add(spec.batch_id)
    first = []

    def run(raw, *, before_claim):
        first.append(load_experiment(raw, PROMPT).batch_id)
        return 1

    for lane in range(16):
        assert worker.poll_pool_experiments(
            PROMPT, tmp_path, SimpleNamespace(rpc=lambda name, params: "open"),
            run, lane=lane, selected=batches,
        ) == 1
    assert set(first) == batches


def test_assigned_shard_rechecks_funding_after_its_own_lanes_go_idle(capsys):
    now = [0]
    waits = []
    queued = iter([(0, set()), (20, {"approved"})])
    spent = []

    def wait_for_next_poll(seconds):
        waits.append(seconds)
        now[0] += seconds

    def tick(args, lane, deadline, *, first_poll):
        if first_poll[1] == {"approved"}:
            spent.append(lane)
            return 1
        return 0

    with ThreadPoolExecutor(8) as executor:
        result = worker.run_governed_lanes(
            argparse.Namespace(max_jobs=1, worker_shard=1), 40, executor=executor, tick=tick,
            first_poll=(20, {"stale"}), refill_poll=lambda: next(queued),
            clock=lambda: now[0], timer_active=lambda: True, sleep=wait_for_next_poll,
        )
    assert result == 8 and sorted(spent) == list(range(32, 40))
    assert waits == [30, 30]
    assert json.loads(capsys.readouterr().out) == {"status": "idle_shard_refill", "shard": 1, "lanes": 8}


def test_idle_shard_obeys_timer_drain_without_resubmitting_work():
    import threading

    active = threading.Event()
    active.set()
    with ThreadPoolExecutor(4) as executor:
        result = worker.run_governed_lanes(
            argparse.Namespace(max_jobs=1, worker_shard=0), 4, executor=executor,
            tick=lambda *args, **kwargs: 0, first_poll=(20, {"stale"}),
            refill_poll=lambda: pytest.fail("polled after drain"),
            timer_active=active.is_set, sleep=lambda _: active.clear(),
        )
    assert result == 0


def test_idle_shard_exits_for_a_restart_once_its_checkout_moves(capsys):
    waits = []
    with ThreadPoolExecutor(4) as executor:
        result = worker.run_governed_lanes(
            argparse.Namespace(max_jobs=1, worker_shard=0), 4, executor=executor,
            tick=lambda *args, **kwargs: 0, first_poll=(20, {"stale"}),
            refill_poll=lambda: pytest.fail("polled after the checkout moved"),
            timer_active=lambda: True, sleep=waits.append, checkout_moved=lambda: True,
        )
    assert result == 0 and waits == [30]
    assert json.loads(capsys.readouterr().out) == {"status": "runner_checkout_moved", "shard": 0}


@pytest.mark.parametrize(
    "outcome", ["funded", "empty", "draining", "deadline", "ambiguous"]
)
def test_idle_peers_recheck_while_an_original_shard_tick_is_still_running(
    monkeypatch, outcome
):
    from concurrent.futures import Future, FIRST_COMPLETED, wait as native_wait

    slow = Future()
    observations = []
    now = [0]
    timer = [True]
    waited = []
    burst_deadlines = set()

    def tick(args, lane, deadline, *, first_poll):
        if first_poll[1] == {"opening"}:
            if outcome == "ambiguous" and lane == 1:
                raise RuntimeError("original outcome is uncertain")
            return 0
        observations.append((lane, slow.done()))
        return 1

    class Shard:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            pass

        def submit(self, fn, args, lane, deadline):
            burst_deadlines.add(deadline)
            if lane == 0:
                assert not slow.done()
                return slow
            result = Future()
            try:
                result.set_result(fn(args, lane, deadline))
            except RuntimeError as exc:
                result.set_exception(exc)
            return result

    def wait(futures, timeout=None, return_when=None):
        assert return_when == FIRST_COMPLETED
        if any(f.done() for f in futures):
            return native_wait(futures, timeout=0, return_when=return_when)
        assert set(futures) == {slow}
        waited.append(timeout)
        if timeout is None or len(waited) > 1:
            slow.set_result(1)
            return native_wait(futures, timeout=0, return_when=return_when)
        assert timeout == 30
        now[0] += timeout
        if outcome == "draining":
            timer[0] = False
        if outcome == "deadline":
            assert len(burst_deadlines) == 1
            now[0] = next(iter(burst_deadlines))
        return set(), set(futures)

    def refill():
        assert timer[0] and now[0] < 1800
        return (0, set()) if outcome == "empty" else (20, {"new work"})

    monkeypatch.setattr("concurrent.futures.wait", wait)
    kwargs = dict(
        executor=Shard(),
        tick=tick,
        first_poll=(20, {"opening"}),
        refill_poll=refill,
        clock=lambda: now[0],
        timer_active=lambda: timer[0],
        sleep=lambda _: timer.__setitem__(0, False),
    )
    args = argparse.Namespace(worker_shard=0, max_jobs=1)
    if outcome == "ambiguous":
        with pytest.raises(RuntimeError, match="unconfirmed operation"):
            worker.run_governed_lanes(args, 4, **kwargs)
    else:
        count = worker.run_governed_lanes(args, 4, **kwargs)
        assert count == (4 if outcome == "funded" else 1)
    assert waited[0] == 30
    expected = (
        [1, 2, 3] if outcome == "funded" else [2, 3] if outcome == "ambiguous" else []
    )
    assert observations == [(lane, False) for lane in expected]


def test_one_unconfirmed_lane_does_not_retire_an_independent_idle_lane():
    seen = []
    def tick(args, lane, deadline, *, first_poll):
        seen.append((lane, next(iter(first_poll[1]))))
        if lane == 64:
            raise OSError("ambiguous original")
        return int(first_poll[1] == {"new"})
    with ThreadPoolExecutor(2) as executor, pytest.raises(RuntimeError, match="unconfirmed"):
        worker.run_governed_lanes(argparse.Namespace(max_jobs=1, worker_shard=2), 66,
            executor=executor, tick=tick, first_poll=(1, {"old"}), refill_poll=lambda: (1, {"new"}),
            timer_active=lambda: True, sleep=lambda _: None)
    assert seen.count((64, "old")) == 1
    assert (64, "new") not in seen
    for lane in range(65, 72):
        assert seen.count((lane, "old")) == seen.count((lane, "new")) == 1
    assert len(seen) == 15


def test_shard_refills_share_one_fresh_native_read_and_recover_after_expiry(tmp_path, monkeypatch):
    from lab_arena.store import ArenaStoreUnavailable

    pack = "pool-" + "a" * 64
    other = "pool-" + "b" * 64
    responses = iter([(40, {pack}), ArenaStoreUnavailable(
        "unavailable", operation="rpc", resource="collection_routable_packs_v1",
        transport_error="ReadTimeout"), (30, {other})])
    calls = []

    def read(_):
        calls.append(True)
        time.sleep(0.03)
        result = next(responses)
        if isinstance(result, Exception):
            raise result
        return result

    monkeypatch.setattr(worker, "_pool_poll", read)
    pollers = [worker._finite_refill_poll(None, directory=tmp_path) for _ in range(4)]
    with ThreadPoolExecutor(max_workers=4) as pool:
        assert list(pool.map(lambda poll: poll(), pollers)) == [(40, {pack})] * 4
    assert len(calls) == 1
    file = tmp_path / ".shard-refill" / "selection.json"
    assert file.stat().st_mode & 0o777 == 0o600
    os.utime(file, (time.time() - 6, time.time() - 6))
    assert pollers[2]() == (0, set())
    assert pollers[0]() == (0, set())
    file.write_text('{"torn":')
    assert pollers[3]() == (30, {other})
    assert len(calls) == 3


@pytest.mark.parametrize("answer", [["pool-" + "c" * 64, "pool-" + "d" * 64], None])
def test_shards_starting_together_share_one_selection_read(tmp_path, answer, monkeypatch):
    monkeypatch.setattr(worker, "_fundable_program", lambda *args: True)
    calls = []

    def rpc(name, args):
        if name == "collection_worker_funding_v1":
            return 35
        assert name == "collection_routable_packs_v1"
        calls.append(name)
        time.sleep(0.2)  # the production read takes seconds
        return answer

    database = SimpleNamespace(rpc=rpc)
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(lambda _: worker._startup_poll(tmp_path, database, shared=True), range(8)))
    assert results == [(35, None if answer is None else set(answer))] * 8 and len(calls) == 1
    file = tmp_path / ".shard-startup" / "selection.json"
    assert file.stat().st_mode & 0o777 == 0o600
    os.utime(file, (time.time() - 6, time.time() - 6))
    worker._startup_poll(tmp_path, database, shared=True)
    assert len(calls) == 2


def test_unavailable_selection_at_start_starts_no_work_instead_of_failing(tmp_path, capsys, monkeypatch):
    from lab_arena.store import ArenaStoreUnavailable
    monkeypatch.setattr(worker, "_fundable_program", lambda *args: True)

    def rpc(name, args):
        if name == "collection_worker_funding_v1":
            return 35
        raise ArenaStoreUnavailable("unavailable", operation="rpc", resource=name, transport_error="ReadTimeout")

    assert worker._startup_poll(tmp_path, SimpleNamespace(rpc=rpc), shared=True) == (0, set())
    assert '"status": "preclaim_store_unavailable"' in capsys.readouterr().err
    with pytest.raises(ValueError):
        db = SimpleNamespace(rpc=lambda name, args: 35 if name == "collection_worker_funding_v1" else ["not-a-pack"])
        worker._startup_poll(tmp_path, db, shared=False)


def test_busy_startup_does_not_replay_old_funding_or_skip_cleanup(tmp_path, monkeypatch, capsys):
    from lab_arena.store import ArenaStoreUnavailable

    batch = "pool-" + "9" * 64
    replies = iter([35, ArenaStoreUnavailable("busy", operation="rpc",
                    resource="collection_worker_funding_v1", code="55P03"), 0, 42])
    calls = []

    def rpc(name, args):
        calls.append(name)
        if name == "collection_routable_packs_v1":
            return [batch]
        assert name == "collection_worker_funding_v1"
        value = next(replies)
        if isinstance(value, Exception):
            raise value
        return value

    monkeypatch.setattr(worker, "_fundable_program", lambda *args: True)
    db = SimpleNamespace(rpc=rpc)
    path = tmp_path / ".shard-startup" / "selection.json"
    store_private_json(path, [batch])  # Previous release stored pack names only.
    assert worker._startup_poll(tmp_path, db, shared=True) == (35, {batch})
    os.utime(path, (time.time() - 6, time.time() - 6))
    for _ in range(8):
        assert worker._startup_poll(tmp_path, db, shared=True) == (0, set())
    assert capsys.readouterr().err.count("preclaim_store_unavailable") == 1
    assert calls.count("collection_worker_funding_v1") == 2
    assert calls.count("collection_routable_packs_v1") == 1
    assert worker._startup_poll(tmp_path, db, shared=False) == (0, set())
    path.write_text('{"torn":')
    assert worker._startup_poll(tmp_path, db, shared=True) == (42, {batch})


def test_unwritable_shared_refill_takes_native_path(tmp_path, monkeypatch):
    pack = "pool-" + "3" * 64
    (tmp_path / ".shard-refill").write_text("invalid cache directory")
    monkeypatch.setattr(worker, "_pool_poll", lambda _: (35, {pack}))
    poll = worker._finite_refill_poll(None, directory=tmp_path)
    assert poll() == (35, {pack})


@pytest.mark.parametrize("tier, shard, limit",
    [(128, 0, 1), (256, 0, 1)]
    + [(tier, shard, 3) for tier in (128, 256) for shard in range(tier // 32)]
)
def test_watched_wide_shard_prepares_the_next_draw_within_its_original_budget(tier, shard, limit):
    from collections import Counter
    from threading import Lock

    calls = Counter()
    guard = Lock()

    def tick(args, lane, deadline, *, first_poll):
        assert args.max_jobs == 1 and args.funded_worker_lanes == tier
        with guard:
            calls[lane] += 1
        return 1

    with ThreadPoolExecutor(33) as workers:
        total = worker.run_governed_lanes(
            argparse.Namespace(max_jobs=limit, worker_shard=shard), tier, executor=workers,
            tick=tick, first_poll=(1, {"frozen"}), refill_poll=lambda: (1, {"frozen"}),
            timer_active=lambda: True,
        )
    native = set(range(32 * shard, 32 * (shard + 1)))
    assert total == sum(calls.values()) == 32 * limit
    assert set(calls) == (native | {512 + shard} if limit > 1 else native)
    assert all(0 < value <= limit for value in calls.values())


@pytest.mark.parametrize('replace_first', [False, True])
def test_large_independent_c4_selection_verifies_only_probed_offers(tmp_path, monkeypatch, replace_first):
    from lab_arena import collection_experiment
    from tests.lab_arena.collection_small_teacher_test import pack

    selected = {}
    for i in range(40):
        raw = pack()
        raw['id'] = f'bounded-correction-{i}'
        batch = load_experiment(raw, PROMPT).batch_id
        store_private_json(tmp_path / (batch + '.json'), raw)
        selected[batch] = raw
    order = sorted(selected)
    if replace_first:
        # A valid manifest inside another batch's file must never reach a native preview.
        (tmp_path / (order[0] + '.json')).write_text(json.dumps(selected[order[-1]]))
    verified = []
    queried = []
    dispatched = []

    def validate(raw, prompt):
        spec = load_experiment(raw, prompt)
        verified.append(spec.batch_id)
        return spec

    def rpc(name, args):
        assert name == 'collection_pool_pack_state_v1'
        assert verified[-1] == args['p_batch']
        queried.append(args['p_batch'])
        return 'open'

    def run(raw, *, before_claim):
        dispatched.append(raw['id'])
        return int(replace_first)

    monkeypatch.setattr(collection_experiment, 'load_experiment', validate)
    assert worker.poll_pool_experiments(PROMPT, tmp_path, SimpleNamespace(rpc=rpc), run,
                                        lane=0, selected=set(selected), regression=False) == int(replace_first)
    if replace_first:
        assert queried == [order[1]]
        assert verified == [order[-1], order[1]]
    else:
        assert verified == queried == order[:8]
    assert dispatched == [selected[batch]['id'] for batch in queried]


def test_expired_funding_capacity_reprices_the_verified_boundary_without_archive(monkeypatch):
    """A live finalized header survives pruning, while the archive can still be behind it."""
    block = 9698436
    anchor = "0x" + "a" * 64
    cached = {"miner_alpha_rao": 147600823680, "tao_rao_per_alpha": 1955499}
    writes = []
    observed = int(time.time())

    def rpc(name, params):
        assert (params["p_epoch"], params["p_boundary"], params["p_hash"]) == (26928, block, anchor)
        if name == "collection_epoch_chain_values_v1":
            return cached
        assert name == "collection_epoch_capacity_v1"
        if params["p_valuation"] is None:
            return False
        writes.append(params["p_valuation"])
        return True

    def pruned(_):
        raise gov.chain.ArenaChainError("archive has not finalized the requested block")

    monkeypatch.setattr(gov, "tao_usd", lambda _: (150_000_000, observed))
    database = SimpleNamespace(rpc=rpc)
    assert gov.register_epoch(database, nullcontext, 26928, block, anchor, pruned) == 26928
    assert len(writes) == 1
    quote = writes[0]
    assert (quote["block"], quote["block_hash"]) == (block, anchor)
    assert quote["price_updated_at"] == observed and quote["tao_price_microusd"] == 150_000_000
    assert quote["emission_microusd"] == cached["miner_alpha_rao"] * cached["tao_rao_per_alpha"] * 150_000_000 // 10**18

    def stale(_):
        raise ValueError("stale TAO/USD price")

    monkeypatch.setattr(gov, "tao_usd", stale)
    with pytest.raises(ValueError, match="stale TAO/USD"):
        gov.register_epoch(database, nullcontext, 26928, block, anchor, pruned)
    assert len(writes) == 1


def test_startup_skips_archive_tail_when_native_selection_is_empty(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from scripts import collection_review

    for i in range(40):
        path = tmp_path / f"pool-{i:064x}.json"
        path.write_text('{"arms":[{"budget_microusd":10,"repeats":1}],"cases":[{}]}')
        path.chmod(0o600)
    reads, calls = [], []
    read_file = collection_review.read_file
    def read(path, **kwargs):
        reads.append(path)
        return read_file(path, **kwargs)
    monkeypatch.setattr(collection_review, "read_file", read)
    def rpc(name, params):
        calls.append(name)
        if name == "collection_worker_funding_v1":
            return 100
        if name == "collection_routable_packs_v1":
            return []
        if name == "collection_pool_pack_state_v1":
            return "complete"
        pytest.fail(name)
    assert worker._startup_poll(tmp_path, SimpleNamespace(rpc=rpc), shared=False) == (0, set())
    assert len(reads) == 1
    assert calls == ["collection_worker_funding_v1", "collection_routable_packs_v1"]


@pytest.mark.parametrize("finite,state,successor,active", [
    (True, "open", False, True),
    (False, "complete", True, True),
    (False, "complete", False, False),
    (True, "running", False, False),
])
def test_startup_keeps_fundable_and_successor_semantics(tmp_path, finite, state, successor, active):
    from types import SimpleNamespace

    batch = "pool-" + "a" * 64
    path = tmp_path / (batch + ".json")
    path.write_text(json.dumps({"arms": [{"budget_microusd": 10, "repeats": 1}],
                                "cases": [{}], "successor_seeds": [1] if successor else []}))
    path.chmod(0o600)
    calls = []
    def rpc(name, params):
        calls.append(name)
        if name == "collection_worker_funding_v1":
            return 100
        if name == "collection_routable_packs_v1":
            return [batch] if finite else None
        if name == "collection_pool_pack_state_v1":
            assert params == {"p_batch": batch, "p_slots": 1}
            return state
        pytest.fail(name)
    result = worker._startup_poll(tmp_path, SimpleNamespace(rpc=rpc), shared=False)
    assert result == ((100, {batch} if finite else None) if active else (0, set()))
    assert calls == ["collection_worker_funding_v1", "collection_routable_packs_v1",
                     "collection_pool_pack_state_v1"]
