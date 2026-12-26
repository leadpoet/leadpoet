"""Dispatch tests use real frozen identities and a simulated clock. No model requests."""
from argparse import Namespace
from concurrent.futures import Future
from types import SimpleNamespace

import pytest

from lab_arena import collection_p_panel_spec as panels
from lab_arena import collection_scorecard, collection_qualification
from scripts import run_locked_collection as worker


def test_retired_or_unbound_routes_cannot_wake_workers_or_hide_valid_work():
    retired = [panels.batch_id("sol_p10"), panels.batch_id("pro_kimi_p9p10_off")]
    current = [panels.batch_id("sol_openai_p10"), panels.batch_id("kimi_p10_off"),
               "pool-" + "b" * 64]
    assert worker._selected_pack_ids(retired) == set()
    assert worker._selected_pack_ids(retired + current) == set(current)
    assert worker._selected_pack_ids(None) is None
    with pytest.raises(ValueError):
        worker._selected_pack_ids(retired + ["broken"])


def test_retired_only_startup_sweeps_leases_and_starts_no_lanes(tmp_path, monkeypatch):
    monkeypatch.setattr(worker, "_fundable_program", lambda *args: True)
    calls = []
    def rpc(name, args):
        calls.append(name)
        if name == "collection_worker_funding_v1":
            return 100
        assert name == "collection_routable_packs_v1"
        return [panels.batch_id("sol_p10")]

    assert worker._startup_poll(tmp_path, SimpleNamespace(rpc=rpc), shared=False) == (0, set())
    assert calls == ["collection_worker_funding_v1", "collection_routable_packs_v1"]


class Immediate:
    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def submit(self, fn, *args):
        future = Future()
        future.set_result(fn(*args))
        return future


def test_frozen_catalog_scan_reuses_the_same_indexes_and_checks_every_match():
    from lab_arena import collection_base_skills as skills, collection_vault

    first = skills.ROSTERS[0]
    indexes = [r.request_index() for r in skills.ROSTERS]
    digests = [r.batch_id() for r in skills.ROSTERS]
    assert all(r.request_index() is index for r, index in zip(skills.ROSTERS, indexes))
    assert all(r.batch_id() is digest for r, digest in zip(skills.ROSTERS, digests))
    assert collection_scorecard.roster_for(digests[-1]) is skills.ROSTERS[-1]
    with pytest.raises(ValueError, match="ambiguous_base_skill_wire"):
        collection_vault._base_skill_request((first, first), first.MODEL, first.hashes[0])


def test_single_model_skill_and_sales_windows_share_only_the_released_width():
    from lab_arena import collection_base_skills as skills
    from lab_arena.collection_sales_index import BATCHES

    batches = [r.batch_id() for r in skills.ROSTERS]
    assert all(worker._wave_width({batch}) == 20 for batch in [*batches, *BATCHES])
    sale = next(iter(BATCHES))
    for packs, expected in (({batches[-1]}, 20), ({sale}, 20), ({sale, batches[-1]}, 40),
                            ({sale, "pool-" + "9" * 64}, 132)):
        seen = []

        def tick(args, lane, deadline, *, first_poll):
            seen.append(lane)
            return 0

        for shard in range(4):
            worker.run_governed_lanes(
                Namespace(max_jobs=64, worker_shard=shard), 128, executor=Immediate(), tick=tick,
                first_poll=(1, packs), refill_poll=lambda: pytest.fail("no new work while draining"),
                timer_active=lambda: True, sleep=lambda _: None, checkout_moved=lambda: True,
            )
        assert len(set(seen)) == len(seen) == expected


@pytest.mark.parametrize("packs,width", [
    ({collection_scorecard.batch_id()}, 20),
    ({panels.batch_id("remainder")}, 20),
    ({collection_qualification.batch_id(), collection_scorecard.batch_id()}, 40),
    ({collection_scorecard.batch_id(), "pool-" + "1" * 64}, 264),
])
def test_wide_shards_share_preview_work_without_reducing_mixed_capacity(packs, width):
    seen = []
    def tick(args, lane, deadline, *, first_poll):
        seen.append(lane)
        return 0

    for shard in range(8):
        assert worker.run_governed_lanes(
            Namespace(max_jobs=64, worker_shard=shard), 256, executor=Immediate(), tick=tick,
            first_poll=(1, packs), refill_poll=lambda: pytest.fail("drain must stop polling"),
            timer_active=lambda: True, sleep=lambda t: None, checkout_moved=lambda: True,
        ) == 0
    assert len(set(seen)) == len(seen) == width
    assert {lane % 4 for lane in seen} == set(range(4))


@pytest.mark.parametrize("tier,count", [(40, 2), (66, 3), (128, 4), (256, 4), (512, 4)])
def test_concurrent_frozen_waves_fill_every_place_even_with_stale_cursors(tier, count, tmp_path):
    from collections import Counter
    from scripts.prepare_collection_experiment import store_private_json

    by_batch = {}
    for stage in ("sol_openai_p10", "kimi_p10_off", "remainder", "sol_openai_p9")[:count]:
        raw, batch, _ = panels.plan(stage)
        store_private_json(tmp_path / (batch + ".json"), raw)
        by_batch[batch] = stage
    previews = Counter()

    def tick(args, lane, deadline, *, first_poll):
        cursor = tmp_path / (f".last-pool-program-{lane}" if lane else ".last-pool-program")
        cursor.write_text(min(by_batch))
        cursor.chmod(0o600)
        def preflight(raw, *, before_claim):
            previews[raw["stage"]] += 1
            return 1
        return worker.poll_pool_experiments({}, tmp_path, SimpleNamespace(rpc=lambda *a: "open"),
                                            preflight, lane=lane, selected=first_poll[1],
                                            regression=False, wave_rank=args.wave_rank)

    for shard in range((tier + 31) // 32):
        worker.run_governed_lanes(
            Namespace(max_jobs=2, worker_shard=shard), tier, executor=Immediate(), tick=tick,
            first_poll=(1, set(by_batch)), refill_poll=lambda: pytest.fail("draining"),
            timer_active=lambda: True, checkout_moved=lambda: True,
        )
    assert previews == {stage: 20 for stage in by_batch.values()}


def test_repeated_held_provider_cannot_hide_an_independent_roster_or_backfill():
    schema = panels.SCHEMA
    groups = [str(i) for i in range(12)]
    active = {key: (0, SimpleNamespace(raw={"schema": schema}, routes={"model": "held"}))
              for key in groups}
    active["11"][1].routes = {"model": "alternate"}
    active["work"] = (0, SimpleNamespace(raw={"program": {"collection": "C2"}}))
    ordered = worker._prioritize_gtm([*groups, "work"], active, False, evaluation_schemas=(schema,), window=8)
    assert ordered[:2] == ["0", "11"] and ordered[7] == "work"
    assert sorted(ordered) == sorted(active)


def test_full_wave_discovers_independent_work_before_any_job_finishes(monkeypatch):
    first = {collection_qualification.batch_id()}
    second = first | {collection_scorecard.batch_id()}
    attempts, waits = [], []
    active = [True]

    class Pending(Immediate):
        def submit(self, fn, *args):
            fn(*args)
            return Future()

    def tick(args, lane, deadline, *, first_poll):
        attempts.append((lane, first_poll[1]))

    def wait(futures, *, timeout, return_when):
        if not waits:
            waits.append(timeout)
            assert len(futures) == 12
            return set(), set(futures)
        assert len(futures) == 32
        active[0] = False
        for future in futures:
            future.set_result(1)
        return set(futures), set()

    monkeypatch.setattr("concurrent.futures.wait", wait)
    assert worker.run_governed_lanes(
        Namespace(max_jobs=2, worker_shard=0), 40, executor=Pending(), tick=tick,
        first_poll=(1, first), refill_poll=lambda: (1, second),
        timer_active=lambda: active[0], checkout_moved=lambda: False,
    ) == 32
    assert waits == [3]
    assert len({lane for lane, _ in attempts}) == 32
    assert [hint for _, hint in attempts] == [first] * 12 + [second] * 20


def test_empty_frozen_wave_narrows_idle_lanes_then_restores_on_progress():
    active = [True]
    seen = []
    selection = (1, {collection_scorecard.batch_id()})

    def tick(args, lane, deadline, *, first_poll):
        seen.append(lane)
        if len(seen) == 10:
            active[0] = False
        return int(len(seen) > 4)

    result = worker.run_governed_lanes(
        Namespace(max_jobs=2, worker_shard=0), 4, executor=Immediate(), tick=tick,
        first_poll=selection, refill_poll=lambda: selection,
        timer_active=lambda: active[0], checkout_moved=lambda: False,
        clock=lambda: 0, sleep=lambda _: None,
    )
    assert result == 6
    assert seen == [0, 1, 2, 3, 0, 1, 0, 1, 2, 3]


def test_more_than_eight_frozen_rosters_rotate_the_first_preview(tmp_path):
    from scripts.prepare_collection_experiment import store_private_json

    stages = (
        "sol_openai_p10", "kimi_p10_off", "remainder", "sol_openai_p9",
        "sol_openai_p8", "pro_p10_off", "pro_p9_off", "opus_p10", "opus_p9",
    )
    batches = set()
    for stage in stages:
        raw, batch, _ = panels.plan(stage)
        store_private_json(tmp_path / (batch + ".json"), raw)
        batches.add(batch)

    class Running:
        def __init__(self):
            self.seen = []

        def rpc(self, name, args):
            assert name == "collection_pool_pack_state_v1"
            self.seen.append(args["p_batch"])
            return "running"

    first_probes = []
    for rank in range(len(batches)):
        database = Running()
        assert worker.poll_pool_experiments(
            {}, tmp_path, database,
            lambda *args, **kwargs: pytest.fail("running pack must not claim"),
            lane=0, selected=batches, regression=False, wave_rank=rank,
        ) == 0
        assert len(database.seen) == 8
        first_probes.append(database.seen[0])

    assert len(set(first_probes)) == len(batches)


def test_short_wave_rechecks_empty_then_drains_without_waiting_thirty_seconds():
    now = [0]
    attempts = []
    selection = (1, {collection_scorecard.batch_id()})
    def tick(args, lane, deadline, *, first_poll):
        attempts.append(now[0])
        return 1
    def refill():
        return selection if now[0] >= 2 else (0, set())
    def advance(delay):
        now[0] += delay
    result = worker.run_governed_lanes(
        Namespace(max_jobs=2, worker_shard=0), 4, executor=Immediate(), tick=tick,
        first_poll=selection, refill_poll=refill, clock=lambda: now[0], sleep=advance,
        timer_active=lambda: True, checkout_moved=lambda: False,
    )
    assert result == 8
    assert attempts == [0] * 4 + [2] * 4


def test_quiet_wave_backs_off_and_keeps_the_drain_check():
    now = [0]
    sleeps = []
    def advance(delay):
        sleeps.append(delay)
        now[0] += delay
    assert worker.run_governed_lanes(
        Namespace(max_jobs=2, worker_shard=0), 4, executor=Immediate(),
        tick=lambda *args, **kw: 0, first_poll=(1, {collection_scorecard.batch_id()}),
        refill_poll=lambda: (0, set()), clock=lambda: now[0], sleep=advance,
        timer_active=lambda: now[0] < 80, checkout_moved=lambda: False,
    ) == 0
    assert sleeps == [1] * 15 + [3] * 20 + [30]


def test_cached_retired_routes_never_reopen_unrestricted_discovery(tmp_path):
    from scripts.prepare_collection_experiment import store_private_json

    folder = tmp_path / ".shard-startup"
    store_private_json(folder / "selection.json", [100, [panels.batch_id("sol_p10")]])
    assert worker._shared_pool_hint(folder, lambda: pytest.fail("cache miss")) == (0, set())


@pytest.mark.parametrize("tier", [4, 16, 40, 66, 128, 256, 512])
def test_even_one_wave_fills_every_available_slot_up_to_the_tier(tier):
    seen = []
    def tick(args, lane, deadline, *, first_poll):
        seen.append(lane)
        return 1

    for shard in range((tier + 31) // 32):
        worker.run_governed_lanes(
            Namespace(max_jobs=1, worker_shard=shard), tier, executor=Immediate(), tick=tick,
            first_poll=(1, {collection_qualification.batch_id()}), refill_poll=lambda: (0, set()),
            timer_active=lambda: True, checkout_moved=lambda: True,
            clock=lambda: 0, sleep=lambda _: pytest.fail("expected checkout drain"),
        )
    assert len(set(seen)) == len(seen) == min(20, tier)


def test_approved_evaluations_precede_generation_and_preserve_earned_checks():
    schema = collection_scorecard.SCHEMA
    active = {
        "generation": (0, SimpleNamespace(raw={"program": {"collection": "C2"}})),
        "repair": (0, SimpleNamespace(raw={"program": {"collection": "C4"}})),
        "check": (0, SimpleNamespace(raw={"program": {"collection": "C1", "sandbox": "P9"}})),
        "first": (0, SimpleNamespace(raw={"schema": schema})),
        "second": (0, SimpleNamespace(raw={"schema": schema})),
    }
    def order(groups, earned=False):
        return worker._prioritize_gtm(groups, active, earned, evaluation_schemas=(schema,), window=8)

    # Start from each lane's rotated offer list. A paused or completed batch
    # disappears from the database selection without leaving a priority flag.
    rotated = ["repair", "second", "check", "first", "generation"]
    assert order(rotated) == ["second", "first", "repair", "generation", "check"]
    assert order(rotated, True) == ["check", "second", "first", "repair", "generation"]
    assert order(["generation", "repair", "check"]) == ["generation", "repair", "check"]


def test_unavailable_benchmarks_leave_one_bounded_preview_for_backfill():
    schema = collection_scorecard.SCHEMA
    batches = [str(i) for i in range(12)]
    active = {g: (0, SimpleNamespace(raw={"schema": schema})) for g in batches}
    active["fallback"] = (0, SimpleNamespace(raw={"program": {"collection": "C1", "sandbox": "P7"}}))
    for groups in (batches, ["fallback", *batches]):
        order = worker._prioritize_gtm(groups, active, False, evaluation_schemas=(schema,), window=8)
        assert order[:7] == batches[:7]
        assert order[7] == ("fallback" if "fallback" in groups else batches[7])
        assert sorted(groups) == sorted(order)

    active["check"] = (0, SimpleNamespace(raw={"program": {"collection": "C1", "sandbox": "P9"}}))
    groups = [*batches, "fallback", "check"]
    order = worker._prioritize_gtm(groups, active, True, evaluation_schemas=(schema,), window=8)
    assert order[:8] == ["check", *batches[:6], "fallback"]
    assert sorted(groups) == sorted(order)


def test_slow_sibling_does_not_leave_three_wave_slots_sleeping_for_thirty_seconds():
    # Shard 1 lost the end of a partial wave. The seven busy siblings saw
    # the next release together, but this shard slept through all 30 seconds.
    now = [0]
    starts = []
    hint = (1, {collection_qualification.batch_id()})

    def tick(args, lane, deadline, *, first_poll):
        starts.append(now[0])
        return int(now[0] >= 49)

    def advance(delay):
        now[0] += delay

    assert worker.run_governed_lanes(
        Namespace(max_jobs=64, worker_shard=1), 256, executor=Immediate(), tick=tick,
        first_poll=hint, refill_poll=lambda: hint if now[0] >= 49 else (0, set()),
        clock=lambda: now[0], sleep=advance, timer_active=lambda: True,
        checkout_moved=lambda: len(starts) == 6,
    ) == 3
    assert starts[:3] == [0, 0, 0]
    assert all(49 <= t <= 52 for t in starts[3:])
