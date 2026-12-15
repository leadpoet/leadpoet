from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

from lab_arena import (
    contracts, icp_disclosure, intent_details_policy, scoring,
    scoring_provider_compat,
)
from lab_arena.service import DEFAULT_BASELINE_SOURCE_URL
from lab_arena.store import ArenaStoreError
from scripts import verify_arena_parallel_round as verification


ROUND_ID = "arena-2026-09-14-proxye2e"
SUBMISSION_ID = "baseline-submission"
REPLAY_SOURCE_ROUND_ID = "arena-2026-09-24"
REPLAY_TARGET_ROUND_ID = "arena-2026-09-24-replay"


def _replay_company(name: str, index: int) -> dict:
    slug = name.casefold().replace(" ", "-")
    return {
        "company_name": name,
        "company_website": f"https://{slug}.example.com/",
        "company_linkedin": f"https://linkedin.com/company/{slug}",
        "industry": "Software",
        "employee_count": "51-200",
        "company_stage": "Series A",
        "country": "United States",
        "state": "CA",
        "intent_details": f"{name} announced a product launch.",
        "intent_signals": [
            {
                "matched_icp_signal": 0,
                "description": "Product launch",
                "date": "2026-09-%02d" % (index + 1),
                "url": f"https://{slug}.example.com/launch",
            }
        ],
        "company_stage_evidence": [],
        "required_attribute": None,
    }


def _replay_source_fixture(monkeypatch):
    source_configuration = {
        "network_name": "finney",
        "netuid": 71,
        "stage_1_icp_count": 1,
        "stage_2_icp_count": 1,
        "integrity_policy": "arena_integrity_v1",
        "intent_details_policy": intent_details_policy.POLICY,
        "schedule": {
            "submission_open": "2026-09-23T00:00:00Z",
            "submission_cutoff": "2026-09-24T00:00:00Z",
        },
    }
    participant_ids = ("source-a", "source-b", "source-c")
    source = {
        "round_id": REPLAY_SOURCE_ROUND_ID,
        "status": "published",
        "icp_set_date": "2026-09-23",
        "evaluation_date": "2026-09-24",
        "benchmark_ref": "arena/source/benchmark.json",
        "configuration_doc": source_configuration,
        "participants": [
            {"submission_id": submission_id}
            for submission_id in participant_ids
        ],
    }
    benchmark = {
        "round_id": REPLAY_SOURCE_ROUND_ID,
        "icps": [
            {"icp_id": "source-0", "prompt": "First ICP"},
            {"icp_id": "source-1", "prompt": "Second ICP"},
        ],
    }
    documents = {}
    runs = []
    groups = {
        ("source-a", 0): [_replay_company("Acme", 0)],
        ("source-a", 1): [],
        ("source-b", 0): [_replay_company("Beta", 1)],
        ("source-b", 1): [_replay_company("Cedar", 2)],
    }
    for submission_id in participant_ids[:2]:
        for position in range(2):
            output_ref = f"arena/source/{submission_id}/{position}.json"
            document = {
                "schema_version": intent_details_policy.COMPANY_ONLY_OUTPUT_SCHEMA,
                "companies": groups[(submission_id, position)],
            }
            documents[output_ref] = json.dumps(document).encode()
            runs.append(
                {
                    "kind": "execute",
                    "status": "accepted",
                    "submission_id": submission_id,
                    "icp_position": position,
                    "run_id": f"{submission_id}:{position}",
                    "output_ref": output_ref,
                    "output_hash": "",
                }
            )
    for position in range(2):
        runs.append(
            {
                "kind": "execute",
                "status": "failed",
                "submission_id": "source-c",
                "icp_position": position,
                "run_id": f"source-c:{position}",
            }
        )
    documents[source["benchmark_ref"]] = json.dumps(benchmark).encode()

    class SourceStore:
        def get_round(self, round_id):
            return source if round_id == REPLAY_SOURCE_ROUND_ID else None

        def list_runs(self, round_id):
            assert round_id == REPLAY_SOURCE_ROUND_ID
            return list(runs)

    def get(ref):
        return documents[ref]

    def get_bounded(ref, maximum):
        value = documents[ref]
        assert len(value) <= maximum
        return value

    monkeypatch.setattr(
        verification,
        "_utc_now",
        lambda: datetime(2026, 9, 24, tzinfo=timezone.utc),
    )
    built = SimpleNamespace(
        store=SourceStore(),
        _objects=SimpleNamespace(get=get, get_bounded=get_bounded),
        config=SimpleNamespace(network_name="finney", netuid=71),
    )
    return built, runs, documents


def test_saved_output_replay_binds_all_published_nonempty_groups_and_archive(monkeypatch):
    built, _runs, _documents = _replay_source_fixture(monkeypatch)

    first = verification._saved_output_replay(
        built, REPLAY_SOURCE_ROUND_ID, REPLAY_TARGET_ROUND_ID
    )
    second = verification._saved_output_replay(
        built, REPLAY_SOURCE_ROUND_ID, REPLAY_TARGET_ROUND_ID
    )

    assert first["archive"] == second["archive"]
    assert first["source_url"].endswith(
        first["evidence"]["archive_hash"].removeprefix("sha256:") + ".tar.gz"
    )
    assert first["evidence"] | {
        "origins": [],
    } == {
        "source_round": REPLAY_SOURCE_ROUND_ID,
        "input_hash": first["evidence"]["input_hash"],
        "archive_hash": contracts.hash_bytes(first["archive"]),
        "archive_size_bytes": len(first["archive"]),
        "evaluation_date": "2026-09-24",
        "output_schema_version": intent_details_policy.COMPANY_ONLY_OUTPUT_SCHEMA,
        "source_benchmark_icp_count": 2,
        "source_participant_count": 3,
        "source_accepted_output_count": 4,
        "omitted_failed_assignment_count": 2,
        "source_failed_attempt_count": 2,
        "omitted_empty_output_count": 1,
        "source_contributor_count": 2,
        "replayed_group_count": 3,
        "replayed_company_count": 3,
        "selection_scope": "all_published_participant_accepted_nonempty_execute_outputs",
        "origins": [],
    }
    assert [origin["source_submission_id"] for origin in first["evidence"]["origins"]] == [
        "source-a",
        "source-b",
        "source-b",
    ]
    assert all(
        origin["source_output_hash"] == origin["target_output_hash"]
        and origin["source_stored_output_hash_present"] is False
        for origin in first["evidence"]["origins"]
    )


def test_saved_output_replay_rejects_noncanonical_or_mismatched_source_hash(monkeypatch):
    built, runs, documents = _replay_source_fixture(monkeypatch)
    first = runs[0]
    document = json.loads(documents[first["output_ref"]])
    document["companies"][0]["contact"] = "removed by V6 normalization"
    documents[first["output_ref"]] = json.dumps(document).encode()

    with pytest.raises(verification.VerificationError, match="output hash"):
        verification._saved_output_replay(
            built, REPLAY_SOURCE_ROUND_ID, REPLAY_TARGET_ROUND_ID
        )

    documents[first["output_ref"]] = json.dumps(
        {
            "schema_version": intent_details_policy.COMPANY_ONLY_OUTPUT_SCHEMA,
            "companies": [_replay_company("Acme", 0)],
        }
    ).encode()
    first["output_hash"] = "sha256:" + "0" * 64
    with pytest.raises(verification.VerificationError, match="output hash"):
        verification._saved_output_replay(
            built, REPLAY_SOURCE_ROUND_ID, REPLAY_TARGET_ROUND_ID
        )


def test_selected_replay_preserves_original_inputs_and_binds_only_selected_outputs(monkeypatch):
    import io
    import tarfile

    built, _runs, _documents = _replay_source_fixture(monkeypatch)
    replay = verification._saved_output_replay(
        built, REPLAY_SOURCE_ROUND_ID, REPLAY_TARGET_ROUND_ID,
        assignments=["source-b:1", "source-a:0"],
    )
    evidence = replay["evidence"]
    assert evidence["selection_scope"].startswith("selected_published_")
    assert evidence["replayed_group_count"] == 2
    assert evidence["source_accepted_output_count"] == 4
    assert evidence["omitted_unselected_output_count"] == 1
    assert evidence["omitted_empty_output_count"] == 1
    assert [(o["source_submission_id"], o["source_icp_position"])
            for o in evidence["origins"]] == [("source-a", 0), ("source-b", 1)]
    assert [o["position"] for o in evidence["origins"]] == [0, 1]
    assert [icp["prompt"] for icp in replay["icps"]] == ["First ICP", "Second ICP"]
    with tarfile.open(fileobj=io.BytesIO(replay["archive"]), mode="r:gz") as archive:
        member = next(m for m in archive.getmembers() if m.name.endswith("outputs.json"))
        outputs = json.load(archive.extractfile(member))
    assert set(outputs) == {icp["icp_id"] for icp in replay["icps"]}
    assert [companies[0]["company_name"] for companies in outputs.values()] == ["Acme", "Cedar"]
    for icp, origin in zip(replay["icps"], evidence["origins"]):
        assert contracts.document_hash(outputs[icp["icp_id"]]) == origin["companies_hash"]
        assert origin["source_output_hash"] == origin["target_output_hash"]


@pytest.mark.parametrize("assignments", [
    [], ["source-a:0", "source-a:0"], ["unknown:0"], ["source-a:9"],
    ["source-a:-1"], ["source-a"], ["source-a:0", "source-a:1"],
    ["source-a:0", "source-c:0"], ["source-a:0"],
])
def test_selected_replay_rejects_invalid_empty_failed_or_undersized_selection(monkeypatch, assignments):
    built, _runs, _documents = _replay_source_fixture(monkeypatch)
    with pytest.raises(verification.VerificationError):
        verification._saved_output_replay(
            built, REPLAY_SOURCE_ROUND_ID, REPLAY_TARGET_ROUND_ID,
            assignments=assignments,
        )


def test_selected_replay_does_not_skip_source_integrity_checks(monkeypatch):
    built, runs, _documents = _replay_source_fixture(monkeypatch)
    runs[0]["output_hash"] = "sha256:" + "0" * 64
    with pytest.raises(verification.VerificationError, match="output hash"):
        verification._saved_output_replay(
            built, REPLAY_SOURCE_ROUND_ID, REPLAY_TARGET_ROUND_ID,
            assignments=["source-b:0", "source-b:1"],
        )


def test_replay_assignment_requires_published_source_and_parser_preserves_selection():
    args = verification.build_parser().parse_args([
        "serve", "--round-id", REPLAY_TARGET_ROUND_ID,
        "--environment-file", "/tmp/gateway.env",
        "--replay-published-round", REPLAY_SOURCE_ROUND_ID,
        "--replay-assignment", "source-a:0", "--replay-assignment", "source-b:1",
    ])
    assert args.replay_assignment == ["source-a:0", "source-b:1"]
    assert args.replay_historical is False
    with pytest.raises(verification.VerificationError, match="published source round"):
        verification._build_pinned_service(
            REPLAY_TARGET_ROUND_ID, replay_assignments=args.replay_assignment,
        )


def test_miner_score_route_requires_saved_replay_and_binds_frozen_source(monkeypatch):
    args = verification.build_parser().parse_args([
        "serve", "--round-id", REPLAY_TARGET_ROUND_ID,
        "--environment-file", "/tmp/gateway.env",
        "--replay-published-round", REPLAY_SOURCE_ROUND_ID,
        "--replay-miner-score-route",
    ])
    assert args.replay_miner_score_route is True
    with pytest.raises(verification.VerificationError, match="requires a published source round"):
        verification._build_pinned_service(
            REPLAY_TARGET_ROUND_ID, replay_miner_score_route=True,
        )

    built, _runs, _documents = _replay_source_fixture(monkeypatch)
    direct = verification._saved_output_replay(
        built, REPLAY_SOURCE_ROUND_ID, REPLAY_TARGET_ROUND_ID,
    )
    routed = verification._saved_output_replay(
        built, REPLAY_SOURCE_ROUND_ID, REPLAY_TARGET_ROUND_ID,
        miner_score_route=True,
    )
    assert routed["archive"] == direct["archive"]
    assert routed["evidence"]["archive_hash"] == direct["evidence"]["archive_hash"]
    assert routed["source_url"] == (
        scoring_provider_compat.SHADOW_REPLAY_ROUTE_PREFIX
        + REPLAY_SOURCE_ROUND_ID + "/"
        + routed["evidence"]["archive_hash"].removeprefix("sha256:")
        + ".tar.gz"
    )
    assert routed["source_url"] != direct["source_url"]
    assert routed["evidence"]["score_provider_route"] == (
        scoring_provider_compat.COMPATIBILITY_VERSION
    )

    target = _replay_target_service()
    target_route_url = (
        scoring_provider_compat.SHADOW_REPLAY_ROUTE_PREFIX
        + REPLAY_SOURCE_ROUND_ID + "/"
        + target._saved_output_replay["archive_hash"].removeprefix("sha256:")
        + ".tar.gz"
    )
    original_source_url = target.config.defaults.baseline_source_url
    target.config.defaults.baseline_source_url = target_route_url
    target.store.row["configuration_doc"]["baseline_source_url"] = target_route_url
    target._saved_output_replay["score_provider_route"] = (
        scoring_provider_compat.COMPATIBILITY_VERSION
    )
    verification._validate_frozen_round(target, target.store.row)
    target.config.defaults.baseline_source_url = original_source_url
    with pytest.raises(verification.VerificationError, match="baseline_source_url"):
        verification._validate_frozen_round(target, target.store.row)


def test_historical_replay_is_explicit_and_rejects_malformed_or_future_source(monkeypatch):
    built, _runs, _documents = _replay_source_fixture(monkeypatch)
    monkeypatch.setattr(
        verification, "_utc_now",
        lambda: datetime(2026, 9, 25, tzinfo=timezone.utc),
    )
    with pytest.raises(verification.VerificationError, match="today's evaluation date"):
        verification._saved_output_replay(
            built, REPLAY_SOURCE_ROUND_ID, "arena-2026-09-25-replay"
        )

    replay = verification._saved_output_replay(
        built, REPLAY_SOURCE_ROUND_ID, "arena-2026-09-25-replay",
        historical=True,
    )
    assert replay["evidence"]["evaluation_date"] == "2026-09-24"
    assert replay["evidence"]["source_schedule"] == {
        "submission_open": "2026-09-23T00:00:00Z",
        "submission_cutoff": "2026-09-24T00:00:00Z",
    }

    source = built.store.get_round(REPLAY_SOURCE_ROUND_ID)
    source["configuration_doc"]["schedule"]["submission_open"] = "invalid"
    with pytest.raises(verification.VerificationError, match="schedule is invalid"):
        verification._saved_output_replay(
            built, REPLAY_SOURCE_ROUND_ID, "arena-2026-09-25-replay",
            historical=True,
        )
    source["configuration_doc"]["schedule"]["submission_open"] = (
        "2026-09-23T00:00:00Z"
    )
    source["icp_set_date"] = "2026-09-22"
    with pytest.raises(verification.VerificationError, match="schedule is invalid"):
        verification._saved_output_replay(
            built, REPLAY_SOURCE_ROUND_ID, "arena-2026-09-25-replay",
            historical=True,
        )
    source["icp_set_date"] = "2026-09-23"
    monkeypatch.setattr(
        verification, "_utc_now",
        lambda: datetime(2026, 9, 23, 23, 59, tzinfo=timezone.utc),
    )
    with pytest.raises(verification.VerificationError, match="schedule is invalid"):
        verification._saved_output_replay(
            built, REPLAY_SOURCE_ROUND_ID, "arena-2026-09-23-replay",
            historical=True,
        )


@pytest.mark.parametrize("active_frozen", [False, True])
def test_historical_replay_service_keeps_source_dates_and_current_deadlines(monkeypatch, active_frozen):
    from lab_arena import api, service, wiring

    built, _runs, _documents = _replay_source_fixture(monkeypatch)
    if active_frozen:
        source = built.store.get_round(REPLAY_SOURCE_ROUND_ID)
        source["status"] = "stage2_scoring"
        source["configuration_doc"]["mode"] = "live"
        for run in _runs:
            if run["status"] == "accepted":
                old_ref = run["output_ref"]
                run.update(round_id=REPLAY_SOURCE_ROUND_ID, terminal_cause="accepted",
                           result_doc={"terminal_status": "accepted"},
                           output_ref=f"arena/{REPLAY_SOURCE_ROUND_ID}/outputs/{run['run_id']}.json")
                _documents[run["output_ref"]] = _documents[old_ref]
                run["output_hash"] = contracts.document_hash(json.loads(_documents[run["output_ref"]]))
    production_service = service.ArenaService

    @dataclass
    class Config:
        defaults: object
        mode: str = "live"
        network_name: str = "finney"
        netuid: int = 71
        pinned_round_id: str | None = None
        reward_signer_factory: object = object()
        baseline_promoter_factory: object = object()
        code_reviewer: object = object()
        baseline_source_fetcher: object = None
        daily_icp_source: object = None

    class InMemoryArenaService(production_service):
        def __init__(self, config):
            self._config = config

    built.config = Config(service.RoundDefaults(
        benchmark_icp_count=10,
        promotion_margin=0.5,
        runner_slot_ceiling=10,
        rewards_enabled=True,
        daily_cutoff_hour_utc=0,
        baseline_source_url="example",
    ))
    monkeypatch.setenv("LAB_ARENA_MODE", "live")
    monkeypatch.setattr(
        verification, "_utc_now",
        lambda: datetime(2026, 9, 27, 1, tzinfo=timezone.utc),
    )
    monkeypatch.setattr(
        wiring, "build_service_from_environment", lambda _mode: (built, None)
    )
    monkeypatch.setattr(service, "ArenaService", InMemoryArenaService)
    monkeypatch.setattr(api, "create_app", lambda _service: "test-app")
    monkeypatch.setattr(
        verification, "_validate_replay_source_archive",
        lambda _service, _round_id, *, required: None,
    )

    replay_service, app = verification._build_pinned_service(
        "arena-2026-09-27-replay",
        **({"replay_active_frozen_round": REPLAY_SOURCE_ROUND_ID,
            "replay_assignments": ["source-a:0", "source-b:1"],
            "replay_miner_score_route": True}
           if active_frozen else {"replay_published_round": REPLAY_SOURCE_ROUND_ID,
                                 "replay_historical": True}),
    )
    cutoff = datetime(2026, 9, 27, 1, tzinfo=timezone.utc)
    schedule = replay_service.build_schedule(cutoff)
    production_schedule = production_service.build_schedule(replay_service, cutoff)
    expected_schedule = dict(production_schedule)
    expected_schedule.update({
        "submission_open": "2026-09-23T00:00:00Z",
        "submission_cutoff": "2026-09-24T00:00:00Z",
    })

    assert app == "test-app"
    assert schedule == expected_schedule
    assert contracts.validate_document(
        schedule, contracts.STAGE_SCHEDULE_FIELDS
    ) == schedule
    ordered = [
        schedule[field.name]
        for field in contracts.STAGE_SCHEDULE_FIELDS
        if field.name in schedule
    ]
    assert ordered == sorted(ordered)
    assert len(set(ordered)) == len(ordered)
    assert schedule["benchmark_deadline"] > cutoff.strftime("%Y-%m-%dT%H:%M:%SZ")
    assert replay_service._saved_output_replay["evaluation_date"] == "2026-09-24"
    assert replay_service._saved_output_replay["icp_set_date"] == "2026-09-23"
    native_evaluation_date = datetime.strptime(
        schedule["submission_cutoff"], "%Y-%m-%dT%H:%M:%SZ"
    ).date().isoformat()
    assert native_evaluation_date == replay_service._saved_output_replay["evaluation_date"]
    native_score_input = scoring.build_scoring_input(
        scored_run_id="historical-replay-run",
        icp={"prompt": "Historical ICP"},
        companies=[],
        policy=scoring.build_scorer_policy(),
        evaluation_date=native_evaluation_date,
    )
    assert native_score_input["evaluation_date"] == "2026-09-24"
    assert replay_service.config.mode == "shadow"
    assert replay_service.config.pinned_round_id == "arena-2026-09-27-replay"
    assert replay_service.config.defaults.rewards_enabled is False
    assert replay_service.config.reward_signer_factory is None
    assert replay_service.config.baseline_promoter_factory is None
    assert replay_service.config.code_reviewer is None


def test_historical_replay_requires_source_and_resume_keeps_frozen_schedule():
    from lab_arena.service import ArenaService, RoundDefaults

    with pytest.raises(verification.VerificationError, match="requires a published source"):
        verification._build_pinned_service(ROUND_ID, replay_historical=True)

    service = _replay_target_service()
    target_round_id = "arena-2026-09-16-replay"
    old_source_ref = (
        f"arena/{ROUND_ID}/sources/"
        f"baseline-{ROUND_ID.removeprefix('arena-')}.tar.gz"
    )
    new_source_ref = (
        f"arena/{target_round_id}/sources/"
        f"baseline-{target_round_id.removeprefix('arena-')}.tar.gz"
    )
    service.object_documents[new_source_ref] = service.object_documents.pop(old_source_ref)
    service.store.row["round_id"] = target_round_id
    service.store.row["configuration_doc"]["round_id"] = target_round_id
    service.config.pinned_round_id = target_round_id
    service.config.defaults.stage_minutes = RoundDefaults().stage_minutes
    source_schedule = {
        "submission_open": "2026-09-14T00:00:00Z",
        "submission_cutoff": "2026-09-15T00:00:00Z",
    }
    schedule_builder = object.__new__(ArenaService)
    schedule_builder._config = SimpleNamespace(defaults=service.config.defaults)

    def build_historical_schedule(cutoff):
        schedule = ArenaService.build_schedule(schedule_builder, cutoff)
        schedule.update(source_schedule)
        return schedule

    runtime_schedule = build_historical_schedule(
        datetime(2026, 9, 16, tzinfo=timezone.utc)
    )
    service.store.row["configuration_doc"]["schedule"] = dict(runtime_schedule)
    service.build_schedule = build_historical_schedule
    service._saved_output_replay.update({
        "historical_source": True,
        "icp_set_date": "2026-09-14",
        "source_schedule": source_schedule,
    })
    verification._validate_frozen_round(service, service.store.row)

    service.store.row["configuration_doc"]["schedule"]["benchmark_deadline"] = (
        "2026-09-16T01:00:01Z"
    )
    with pytest.raises(verification.VerificationError, match="replay_runtime_schedule"):
        verification._validate_frozen_round(service, service.store.row)
    service.store.row["configuration_doc"]["schedule"] = dict(runtime_schedule)

    service.store.row["configuration_doc"]["schedule"]["submission_cutoff"] = (
        "2026-09-16T00:00:00Z"
    )
    with pytest.raises(verification.VerificationError, match="replay_source_schedule"):
        verification._validate_frozen_round(service, service.store.row)
    service.store.row["configuration_doc"]["schedule"] = dict(runtime_schedule)

    service.store.row["configuration_doc"]["scorer_image_digest"] = (
        "sha256:" + "b" * 64
    )
    with pytest.raises(verification.VerificationError, match="scorer_image_digest"):
        verification._validate_frozen_round(service, service.store.row)


def test_new_shadow_target_id_must_use_current_utc_date():
    class EmptyStore:
        def get_round(self, _round_id):
            return None

    service = SimpleNamespace(store=EmptyStore())
    with pytest.raises(verification.VerificationError, match="current UTC date"):
        verification._create_or_resume(
            service,
            "arena-2026-09-26-historical",
            now=datetime(2026, 9, 27, tzinfo=timezone.utc),
        )


def test_specialized_shadow_verifier_preserves_current_count_and_margin(monkeypatch):
    from lab_arena import api, service, wiring

    @dataclass
    class Defaults:
        benchmark_icp_count: int = 10
        promotion_margin: float = 0.5
        runner_slot_ceiling: int = 10
        rewards_enabled: bool = True
        daily_cutoff_hour_utc: int = 0
        baseline_source_url: str = "example"

    @dataclass
    class Config:
        defaults: Defaults
        mode: str = "live"
        pinned_round_id: str | None = None
        reward_signer_factory: object = object()
        baseline_promoter_factory: object = object()
        code_reviewer: object = object()

    monkeypatch.setenv("LAB_ARENA_MODE", "live")
    monkeypatch.setattr(wiring, "build_service_from_environment", lambda _mode: (SimpleNamespace(config=Config(Defaults())), None))
    monkeypatch.setattr(service, "ArenaService", lambda config: SimpleNamespace(config=config))
    monkeypatch.setattr(api, "create_app", lambda _service: "test-app")

    built, app = verification._build_pinned_service(ROUND_ID)
    assert app == "test-app"
    assert built.config.defaults.benchmark_icp_count == 10
    assert built.config.defaults.promotion_margin == 0.5
    assert built.config.mode == "shadow"
    assert built.config.pinned_round_id == ROUND_ID


def _configuration(*, count=10, parallel=False):
    configuration = {
        "round_id": ROUND_ID,
        "mode": "shadow",
        "network_name": "finney",
        "netuid": 71,
        "rewards_enabled": False,
        "stage_1_icp_count": (count + 1) // 2,
        "stage_2_icp_count": count // 2,
        "promotion_margin": 0.5,
        "runner_slot_ceiling": 10,
        "baseline_hotkey": "baseline-hotkey",
        "baseline_source_url": DEFAULT_BASELINE_SOURCE_URL,
        "scorer_image_digest": "sha256:" + "a" * 64,
        "scorer_image_reference": "registry.example/scorer@sha256:" + "a" * 64,
        "runner_hotkeys": ["runner-hotkey"],
        "benchmark_disclosure_policy": icp_disclosure.DELAYED_DISCLOSURE_POLICY,
        "integrity_policy": "arena_integrity_v1",
        "intent_details_policy": intent_details_policy.POLICY,
        "schedule": {
            "submission_open": "2026-09-14T00:00:00Z",
            "submission_cutoff": "2026-09-15T00:00:00Z",
        },
    }
    if parallel:
        configuration["parallel_twenty_icp_execution"] = True
    else:
        configuration["execution_sequence_policy"] = (
            contracts.BASELINE_SCORED_FIRST_POLICY
        )
    return configuration


def _provider_cost(kind, amount, count):
    return {
        "kind": kind,
        "provider": "openrouter",
        "settled_microusd": amount,
        "reserved_or_uncertain_microusd": 0,
        "inflight_calls": 0,
        "uncertain_calls": 0,
        "refused_calls": 0,
        "call_count": count,
        "successful_microusd": amount,
        "successful_calls": count,
        "success_unresolved_microusd": 0,
        "success_unresolved_calls": 0,
    }


class Store:
    def __init__(self, *, count=10, parallel=False):
        execution_cost = _provider_cost("execute", 123, count)
        score_cost = _provider_cost("score", 456, count)
        self.row = {
            "round_id": ROUND_ID,
            "status": "published",
            "status_generation": 9,
            "stage_generation": 6,
            "champion_funding_frozen": True,
            "champion_submission_id": None,
            "icp_set_date": "2026-09-14",
            "evaluation_date": "2026-09-15",
            "benchmark_ref": "arena/benchmarks/2026-09-14.json",
            "configuration_doc": _configuration(count=count, parallel=parallel),
            "participants": [
                {
                    "submission_id": SUBMISSION_ID,
                    "miner_hotkey": "baseline-hotkey",
                    "is_king": True,
                }
            ],
            "king_outcome": "no_king",
            "cancel_reason": None,
            "publication_doc": {
                "final_ranking": [
                    {
                        "submission_id": SUBMISSION_ID,
                        "miner_hotkey": "baseline-hotkey",
                        "is_baseline": True,
                        "rank": 1,
                        "final_score": 77.5,
                        "eligible": True,
                        "eligibility_reason": "eligible",
                        "cost_summary": {
                            "execution": {"settled_microusd": 123},
                            "judge": {"settled_microusd": 456},
                        },
                    }
                ]
            },
        }
        self.runs = []
        for kind in ("execute", "score"):
            for position in range(count):
                if kind == "execute":
                    wave = 0 if position < 10 else 10
                    resource_summary = {
                        "web_egress": {
                            "worker_slot": position % 10,
                            "exit_fingerprint": "exit%012d" % (position % 10),
                        }
                    }
                else:
                    wave = 30 + position
                    resource_summary = {}
                self.runs.append(
                    {
                        "kind": kind,
                        "run_id": "%s-%d-run" % (kind, position),
                        "assignment_id": "%s-%d" % (kind, position),
                        "submission_id": SUBMISSION_ID,
                        "icp_position": position,
                        "status": "accepted",
                        "runner_hotkey": "runner-hotkey",
                        "output_ref": "arena/output/%s/%d.json" % (kind, position),
                        "scored_run_id": (
                            "execute-%d-run" % position if kind == "score" else None
                        ),
                        "per_icp_score": 77.5 if kind == "execute" else None,
                        "result_doc": {
                            "terminal_status": "accepted",
                            "started_at": "2026-09-14T00:00:%02dZ" % wave,
                            "finished_at": "2026-09-14T00:00:%02dZ" % (wave + 10),
                            "resource_summary": resource_summary,
                        },
                    }
                )
        self.costs = {
            "submission_id": SUBMISSION_ID,
            "providers": [execution_cost, score_cost],
        }

    def get_round(self, round_id):
        return self.row if round_id == ROUND_ID else None

    def list_runs(self, round_id):
        assert round_id == ROUND_ID
        return list(self.runs)

    def submission_costs(self, submission_id):
        assert submission_id == SUBMISSION_ID
        return self.costs

    def list_submissions(self, round_id):
        assert round_id == ROUND_ID
        return [{"submission_id": SUBMISSION_ID, "is_king": True}]

    def provider_funding(self, run_id, provider):
        assert run_id and provider in contracts.PROVIDERS
        return {
            "status": "available",
            "funding_source": "host",
            "champion_funding": False,
            "credential_submission_id": None,
            "credential_miner_hotkey": None,
            "restart_required": False,
        }

    def list_ledger(self, *, run_id):
        assert run_id
        return [{"funding_source": "host"}]


class Service:
    def __init__(self, *, count=10, parallel=False):
        self.store = Store(count=count, parallel=parallel)
        self.current_time = datetime(2026, 9, 16, tzinfo=timezone.utc)
        self.object_get_calls = 0
        self._objects = SimpleNamespace(get_bounded=self._get_bounded)
        self.object_documents = {}
        for run in self.store.runs:
            if run["kind"] == "execute":
                document = {
                    "schema_version": intent_details_policy.COMPANY_ONLY_OUTPUT_SCHEMA,
                    "companies": [],
                }
            else:
                document = {
                    "schema_version": scoring.SCORING_OUTPUT_SCHEMA_VERSION,
                    "scored_run_id": run["scored_run_id"],
                    "breakdowns": [],
                }
                run["output_hash"] = contracts.document_hash(document)
            self.object_documents[run["output_ref"]] = json.dumps(document).encode()
        self.config = SimpleNamespace(
            mode="shadow",
            pinned_round_id=ROUND_ID,
            network_name="finney",
            netuid=71,
            defaults=SimpleNamespace(
                baseline_hotkey="baseline-hotkey",
                baseline_source_url=DEFAULT_BASELINE_SOURCE_URL,
                scorer_image_digest="sha256:" + "a" * 64,
                scorer_image_reference=(
                    "registry.example/scorer@sha256:" + "a" * 64
                ),
                runner_hotkeys=("runner-hotkey",),
                benchmark_icp_count=count,
                promotion_margin=0.5,
                runner_slot_ceiling=10,
            ),
        )
        self.calls = []

    def now(self):
        return self.current_time

    def _get_bounded(self, ref, max_bytes):
        self.object_get_calls += 1
        value = self.object_documents[ref]
        if len(value) > max_bytes:
            raise ValueError("object is too large")
        return value

    def public_results(self, round_id, submission_id):
        assert (round_id, submission_id) == (ROUND_ID, SUBMISSION_ID)
        disclosed = icp_disclosure.baseline_disclosure(
            self.store.row, self.store.runs, now=self.now()
        )
        if disclosed is None:
            return {
                "outputs": {},
                "run_results": [],
                "scores": {"stage_1": [], "stage_2": []},
                "public_icp_status": "pending",
                "public_icp_count": 0,
                "submission_scores": {"stage_1": 76.0, "final": 77.5},
            }
        stage_one_count = int(
            self.store.row["configuration_doc"]["stage_1_icp_count"]
        )
        return {
            "outputs": {
                "run-%d" % position: {"companies": []}
                for position in range(len(self.store.runs) // 2)
            },
            "run_results": [{} for _position in range(len(self.store.runs) // 2)],
            "scores": {
                "stage_1": [
                    {"icp_position": position}
                    for position in range(stage_one_count)
                ],
                "stage_2": [
                    {"icp_position": position}
                    for position in range(
                        stage_one_count, len(self.store.runs) // 2
                    )
                ],
            },
            "public_icp_status": "ready",
            "public_icp_count": len(self.store.runs) // 2,
            "submission_scores": {"stage_1": 76.0, "final": 77.5},
        }

    def advance_round(self, round_id):
        self.calls.append(("advance", round_id))
        return {"status": "terminal", "round_status": "published"}

    def reconcile_closed_provider_costs(self):
        self.calls.append(("reconcile", ROUND_ID))
        return {"status": "none"}


def _replay_target_service() -> Service:
    service = Service(count=2)
    archive = b"deterministic replay archive"
    archive_hash = contracts.hash_bytes(archive)
    source_url = (
        "https://arena.invalid/saved-output-replay/"
        f"{archive_hash.removeprefix('sha256:')}.tar.gz"
    )
    service.store.row["configuration_doc"]["baseline_source_url"] = source_url
    service.config.defaults.baseline_source_url = source_url
    service.store.row["publication_doc"]["final_ranking"][0]["cost_summary"][
        "execution"
    ]["settled_microusd"] = 0
    execute_cost = _provider_cost_row(service, "execute")
    execute_cost.update({field: 0 for field in verification.LEDGER_FIELDS})
    benchmark = {
        "round_id": ROUND_ID,
        "icps": [
            {"icp_id": f"{ROUND_ID}:replay:{position}", "prompt": f"Replay {position}"}
            for position in range(2)
        ],
    }
    service.object_documents[service.store.row["benchmark_ref"]] = json.dumps(
        benchmark
    ).encode()
    source_ref = (
        f"arena/{ROUND_ID}/sources/"
        f"baseline-{ROUND_ID.removeprefix('arena-')}.tar.gz"
    )
    service.object_documents[source_ref] = archive
    origins = []
    for position, run in enumerate(
        row for row in service.store.runs if row["kind"] == "execute"
    ):
        companies = [_replay_company("Target %d" % position, position)]
        document = {
            "schema_version": intent_details_policy.COMPANY_ONLY_OUTPUT_SCHEMA,
            "companies": companies,
        }
        service.object_documents[run["output_ref"]] = json.dumps(document).encode()
        document_hash = contracts.document_hash(document)
        run["output_hash"] = ""
        origins.append(
            {
                "position": position,
                "source_round": REPLAY_SOURCE_ROUND_ID,
                "source_run_id": f"source:{position}",
                "source_submission_id": "source-a",
                "source_icp_position": position,
                "source_output_hash": document_hash,
                "source_stored_output_hash_present": False,
                "target_output_hash": document_hash,
                "original_icp_hash": contracts.document_hash(
                    {"prompt": f"Replay {position}"}
                ),
                "companies_hash": contracts.document_hash(companies),
                "company_count": 1,
            }
        )
    service._objects = SimpleNamespace(
        get=lambda ref: service.object_documents[ref],
        get_bounded=service._get_bounded,
    )
    service._saved_output_replay = {
        "source_round": REPLAY_SOURCE_ROUND_ID,
        "input_hash": "sha256:" + "1" * 64,
        "archive_hash": archive_hash,
        "archive_size_bytes": len(archive),
        "evaluation_date": service.store.row["evaluation_date"],
        "output_schema_version": intent_details_policy.COMPANY_ONLY_OUTPUT_SCHEMA,
        "source_benchmark_icp_count": 2,
        "source_participant_count": 1,
        "source_accepted_output_count": 2,
        "omitted_failed_assignment_count": 0,
        "source_failed_attempt_count": 0,
        "omitted_empty_output_count": 0,
        "source_contributor_count": 1,
        "replayed_group_count": 2,
        "replayed_company_count": 2,
        "selection_scope": "all_published_participant_accepted_nonempty_execute_outputs",
        "origins": origins,
    }
    return service


def test_route_and_funding_read_each_run_once_per_replay_proof():
    service = _replay_target_service()
    service._saved_output_replay["score_provider_route"] = scoring_provider_compat.COMPATIBILITY_VERSION
    reads = []
    reservation = {
        "entry_kind": "reservation", "operation_id": "scrapingdog.scrape",
        "provider": "deepline", "funding_source": "host",
        "entry_doc": {
            "compatibility_version": scoring_provider_compat.COMPATIBILITY_VERSION,
            "effective_operation_id": scoring_provider_compat.EFFECTIVE_OPERATION_ID,
            "adapter": "firecrawl_raw_html",
        },
    }

    def ledger(*, run_id):
        reads.append(run_id)
        return [reservation]

    service.store.list_ledger = ledger
    run_ids = [run["run_id"] for run in service.store.runs]
    evidence = verification._evidence(service, ROUND_ID)
    assert evidence["proof"] == {"complete": True, "errors": []}
    assert evidence["ledger_funding"] == {"entry_count": 4, "sources": ["host"], "all_host": True}
    assert evidence["replay_score_route_ledger"]["host_compat_reservations"] == 2
    assert reads == run_ids

    reads.clear()
    reservation["funding_source"] = "miner"
    changed = verification._evidence(service, ROUND_ID)
    assert {"ledger_funding_source", "replay_score_provider_route"} <= set(changed["proof"]["errors"])
    assert changed["replay_score_route_ledger"]["mismatched_reservations"] == 2
    assert reads == run_ids


def test_replay_evidence_requires_exact_outputs_and_zero_execute_provider_use():
    service = _replay_target_service()

    document = verification._evidence(service, ROUND_ID)

    assert document["proof"] == {"complete": True, "errors": []}
    assert document["saved_output_replay"]["replayed_group_count"] == 2
    assert document["durable_outputs"]["execute"]["stored_hash_count"] == 0

    charged = _replay_target_service()
    _provider_cost_row(charged, "execute")["call_count"] = 1
    charged_document = verification._evidence(charged, ROUND_ID)
    assert "replay_execute_provider_use" in charged_document["proof"]["errors"]

    changed = _replay_target_service()
    changed._saved_output_replay["origins"][0]["target_output_hash"] = (
        "sha256:" + "0" * 64
    )
    changed_document = verification._evidence(changed, ROUND_ID)
    assert "replay_output_changed" in changed_document["proof"]["errors"]


def test_replay_resume_rejects_archive_or_output_schema_mismatch():
    service = _replay_target_service()
    source_ref = (
        f"arena/{ROUND_ID}/sources/"
        f"baseline-{ROUND_ID.removeprefix('arena-')}.tar.gz"
    )
    service.object_documents[source_ref] = b"different archive"

    with pytest.raises(verification.VerificationError, match="archive differs"):
        verification._validate_frozen_round(service, service.store.row)

    schema_changed = _replay_target_service()
    schema_changed._saved_output_replay["output_schema_version"] = (
        intent_details_policy.OUTPUT_SCHEMA
    )
    with pytest.raises(verification.VerificationError, match="replay_output_schema"):
        verification._validate_frozen_round(schema_changed, schema_changed.store.row)


def test_published_evidence_requires_all_configured_outputs_scores_and_costs():
    service = Service()

    document = verification._evidence(service, ROUND_ID)

    assert document["proof"] == {"complete": True, "errors": []}
    assert document["execution"]["assignment_count"] == 10
    assert document["execution"]["accepted_output_ref_count"] == 10
    assert document["execution"]["scored_assignment_count"] == 10
    assert document["scoring"]["assignment_count"] == 10
    assert document["scoring"]["accepted_output_ref_count"] == 10
    assert document["execution_timing"] == {
        "accepted_interval_count": 10,
        "invalid_result_count": 0,
        "failed_attempt_interval_count": 0,
        "invalid_failed_attempt_interval_count": 0,
        "runner_hotkeys": ["runner-hotkey"],
        "worker_slots": list(range(10)),
        "exit_fingerprint_count": 10,
        "invalid_failed_attempt_evidence_count": 0,
        "concurrency_evidence": "overlapping_valid_attempt_intervals",
        "physical_concurrency_evidence": "operator_sandbox_pid_observations_required",
        "concurrency_high_water_lower_bound": 10,
        "first_batch_concurrency_high_water_lower_bound": 10,
        "second_batch_concurrency_high_water_lower_bound": 0,
        "first_batch_latest_finish": "2026-09-14T00:00:10Z",
        "second_batch_earliest_start": None,
        "second_batch_started_after_first_finished": False,
    }
    assert document["public_result"]["output_count"] == 10
    assert document["durable_outputs"] == {
        "execute": {
            "accepted_count": 10,
            "verified_count": 10,
            "stored_hash_count": 0,
            "invalid_count": 0,
            "contact_field_count": 0,
        },
        "score": {
            "accepted_count": 10,
            "verified_count": 10,
            "stored_hash_count": 10,
            "invalid_count": 0,
        },
    }
    assert document["disclosure"] == {
        "status": "ready",
        "public_at": "2026-09-16T00:00:00Z",
        "policy": icp_disclosure.DELAYED_DISCLOSURE_POLICY,
    }
    assert document["ledger_funding"] == {
        "entry_count": 20,
        "sources": ["host"],
        "all_host": True,
    }
    assert document["ledger"][0]["totals"] == {
        "execute": {
            **{field: 0 for field in verification.LEDGER_FIELDS},
            "settled_microusd": 123,
            "call_count": 10,
            "successful_microusd": 123,
            "successful_calls": 10,
        },
        "score": {
            **{field: 0 for field in verification.LEDGER_FIELDS},
            "settled_microusd": 456,
            "call_count": 10,
            "successful_microusd": 456,
            "successful_calls": 10,
        },
    }

    service.store.runs.append(dict(service.store.runs[0]))
    incomplete = verification._evidence(service, ROUND_ID)
    assert incomplete["proof"]["complete"] is False
    assert "execute_accepted_uniqueness" in incomplete["proof"]["errors"]


def test_published_evidence_accepts_sequential_proxy_worker_rotation():
    service = Service(count=2)
    service.store.row["configuration_doc"]["runner_slot_ceiling"] = 1
    service.config.defaults.runner_slot_ceiling = 1
    execution = [run for run in service.store.runs if run["kind"] == "execute"]
    for position, run in enumerate(execution):
        run["result_doc"]["started_at"] = (
            "2026-09-14T00:01:%02dZ" % (position * 11)
        )
        run["result_doc"]["finished_at"] = (
            "2026-09-14T00:01:%02dZ" % (position * 11 + 10)
        )

    document = verification._evidence(service, ROUND_ID)

    assert document["proof"] == {"complete": True, "errors": []}
    assert document["execution_timing"]["worker_slots"] == [0, 1]
    assert document["execution_timing"]["exit_fingerprint_count"] == 2
    assert document["execution_timing"]["concurrency_high_water_lower_bound"] == 1


def test_published_evidence_rejects_worker_slot_egress_identity_conflict():
    service = Service(count=2)
    execution = [run for run in service.store.runs if run["kind"] == "execute"]
    execution[1]["result_doc"]["resource_summary"]["web_egress"][
        "exit_fingerprint"
    ] = execution[0]["result_doc"]["resource_summary"]["web_egress"][
        "exit_fingerprint"
    ]

    document = verification._evidence(service, ROUND_ID)

    assert document["execution_timing"]["invalid_result_count"] == 1
    assert "execution_result_evidence" in document["proof"]["errors"]


def test_failed_attempt_registers_new_worker_and_contributes_to_overlap_cap():
    service = Service(count=2)
    service.store.row["configuration_doc"]["runner_slot_ceiling"] = 1
    service.config.defaults.runner_slot_ceiling = 1
    execution = [run for run in service.store.runs if run["kind"] == "execute"]
    for position, run in enumerate(execution):
        run["result_doc"]["started_at"] = (
            "2026-09-14T00:01:%02dZ" % (position * 11)
        )
        run["result_doc"]["finished_at"] = (
            "2026-09-14T00:01:%02dZ" % (position * 11 + 10)
        )
    failed = {
        **execution[1],
        "run_id": "execute-1-initial-failed",
        "status": "failed",
        "output_ref": "",
        "per_icp_score": None,
        "result_doc": {
            **execution[1]["result_doc"],
            "terminal_status": "model_error",
            "started_at": "2026-09-14T00:01:09Z",
            "finished_at": "2026-09-14T00:01:12Z",
            "resource_summary": {
                "web_egress": {
                    "worker_slot": 2,
                    "exit_fingerprint": "exit000000000002",
                }
            },
        },
    }
    service.store.runs.append(failed)

    document = verification._evidence(service, ROUND_ID)

    timing = document["execution_timing"]
    assert timing["failed_attempt_interval_count"] == 1
    assert timing["worker_slots"] == [0, 1, 2]
    assert timing["concurrency_high_water_lower_bound"] == 2
    assert "execution_high_water" in document["proof"]["errors"]


def test_failed_attempt_worker_identity_conflict_fails_proof():
    service = Service(count=2)
    execution = [run for run in service.store.runs if run["kind"] == "execute"]
    failed = {
        **execution[1],
        "run_id": "execute-1-conflicting-failure",
        "status": "failed",
        "output_ref": "",
        "per_icp_score": None,
        "result_doc": {
            **execution[1]["result_doc"],
            "terminal_status": "model_error",
            "resource_summary": {
                "web_egress": {
                    "worker_slot": 0,
                    "exit_fingerprint": "exit000000000001",
                }
            },
        },
    }
    service.store.runs.append(failed)

    document = verification._evidence(service, ROUND_ID)

    assert document["execution_timing"]["invalid_failed_attempt_evidence_count"] == 1
    assert "execution_failed_attempt_evidence" in document["proof"]["errors"]


def test_failed_attempt_without_result_is_not_a_concurrency_interval():
    service = Service(count=2)
    execution = [run for run in service.store.runs if run["kind"] == "execute"]
    failed = {
        **execution[1],
        "run_id": "execute-1-failed-before-result",
        "status": "failed",
        "output_ref": "",
        "per_icp_score": None,
        "result_doc": {},
    }
    service.store.runs.append(failed)

    document = verification._evidence(service, ROUND_ID)

    timing = document["execution_timing"]
    assert document["proof"] == {"complete": True, "errors": []}
    assert timing["failed_attempt_interval_count"] == 0
    assert timing["invalid_failed_attempt_interval_count"] == 1
    assert timing["invalid_failed_attempt_evidence_count"] == 0


def test_published_evidence_rejects_execution_above_slot_ceiling():
    service = Service(count=2)
    service.store.row["configuration_doc"]["runner_slot_ceiling"] = 1
    service.config.defaults.runner_slot_ceiling = 1

    document = verification._evidence(service, ROUND_ID)

    assert document["execution_timing"]["concurrency_high_water_lower_bound"] == 2
    assert "execution_high_water" in document["proof"]["errors"]


def _provider_cost_row(service, kind):
    return next(
        row for row in service.store.costs["providers"] if row["kind"] == kind
    )


@pytest.mark.parametrize("kind", ("execute", "score"))
def test_current_cost_proof_keeps_terminal_failed_uncertainty_as_audit_evidence(
    kind,
):
    service = Service()
    service.store.row["configuration_doc"]["sourcing_cost_eligibility_policy"] = (
        contracts.PER_ICP_SUCCESSFUL_CALLS_COST_POLICY
    )
    provider = _provider_cost_row(service, kind)
    provider["call_count"] += 1
    provider["uncertain_calls"] = 1

    document = verification._evidence(service, ROUND_ID)

    assert document["proof"] == {"complete": True, "errors": []}
    assert document["ledger"][0]["totals"][kind]["uncertain_calls"] == 1
    assert document["ledger"][0]["totals"][kind][
        "reserved_or_uncertain_microusd"
    ] == 0
    assert document["ledger"][0]["totals"][kind][
        "success_unresolved_calls"
    ] == 0


@pytest.mark.parametrize("kind", ("execute", "score"))
def test_legacy_cost_proof_still_rejects_terminal_uncertainty(kind):
    service = Service()
    provider = _provider_cost_row(service, kind)
    provider["call_count"] += 1
    provider["uncertain_calls"] = 1

    document = verification._evidence(service, ROUND_ID)

    assert "open_costs" in document["proof"]["errors"]


@pytest.mark.parametrize("kind", ("execute", "score"))
@pytest.mark.parametrize(
    "blocked_state",
    (
        {"inflight_calls": 1},
        {"uncertain_calls": 1, "success_unresolved_calls": 1},
        {"uncertain_calls": 1, "success_unresolved_microusd": 1},
        {"uncertain_calls": 1, "reserved_or_uncertain_microusd": 1},
    ),
    ids=(
        "active-call",
        "possible-success-call",
        "possible-success-amount",
        "nonzero-hold",
    ),
)
def test_current_cost_proof_rejects_open_or_potentially_billable_state(
    kind, blocked_state,
):
    service = Service()
    service.store.row["configuration_doc"]["sourcing_cost_eligibility_policy"] = (
        contracts.PER_ICP_SUCCESSFUL_CALLS_COST_POLICY
    )
    _provider_cost_row(service, kind).update(blocked_state)

    document = verification._evidence(service, ROUND_ID)

    assert "open_costs" in document["proof"]["errors"]


def test_pre_disclosure_evidence_requires_pending_public_projection_and_private_objects():
    service = Service()
    service.current_time = datetime(2026, 9, 15, 12, tzinfo=timezone.utc)

    document = verification._evidence(service, ROUND_ID)

    assert document["proof"] == {"complete": True, "errors": []}
    assert document["disclosure"] == {
        "status": "pending",
        "public_at": "2026-09-16T00:00:00Z",
        "policy": icp_disclosure.DELAYED_DISCLOSURE_POLICY,
    }
    assert document["public_result"] == {
        "output_count": 0,
        "run_result_count": 0,
        "stage_1_score_count": 0,
        "stage_2_score_count": 0,
        "scored_positions": [],
        "public_icp_status": "pending",
        "public_icp_count": 0,
        "contact_verifications_present": False,
        "contact_verification_count": 0,
        "submission_scores": {"stage_1": 76.0, "final": 77.5},
    }
    assert document["durable_outputs"]["execute"]["verified_count"] == 10
    assert document["durable_outputs"]["score"]["verified_count"] == 10

    original = service.public_results

    def leaking_public_results(round_id, submission_id):
        result = original(round_id, submission_id)
        result["outputs"] = {"private-run": {"companies": []}}
        return result

    service.public_results = leaking_public_results
    leaked = verification._evidence(service, ROUND_ID)
    assert "public_outputs_pending_contract" in leaked["proof"]["errors"]

    def leaking_score_results(round_id, submission_id):
        result = original(round_id, submission_id)
        result["scores"]["stage_1"] = [{"icp_position": 0}]
        return result

    service.public_results = leaking_score_results
    leaked = verification._evidence(service, ROUND_ID)
    assert "public_outputs_pending_contract" in leaked["proof"]["errors"]

    def leaking_contact_results(round_id, submission_id):
        result = original(round_id, submission_id)
        result["contact_verifications"] = {"private-run": [{}]}
        return result

    service.public_results = leaking_contact_results
    leaked = verification._evidence(service, ROUND_ID)
    assert "public_outputs_pending_contract" in leaked["proof"]["errors"]


def test_durable_objects_are_read_only_at_terminal_state_and_cached_by_identity():
    service = Service()
    service.store.row["status"] = "scoring_2"

    active = verification._evidence(service, ROUND_ID)

    assert active["durable_outputs"] is None
    assert service.object_get_calls == 0

    service.store.row["status"] = "published"
    verification._evidence(service, ROUND_ID)
    assert service.object_get_calls == 20
    verification._evidence(service, ROUND_ID)
    assert service.object_get_calls == 20


def test_published_evidence_rejects_an_invalid_durable_score_object():
    service = Service()
    score = next(run for run in service.store.runs if run["kind"] == "score")
    score["output_hash"] = "sha256:" + "0" * 64

    document = verification._evidence(service, ROUND_ID)

    assert document["durable_outputs"]["score"] == {
        "accepted_count": 10,
        "verified_count": 9,
        "stored_hash_count": 10,
        "invalid_count": 1,
    }
    assert "durable_score_outputs" in document["proof"]["errors"]


def test_company_only_evidence_checks_raw_durable_contact_fields():
    service = Service()
    execution = next(
        run for run in service.store.runs if run["kind"] == "execute"
    )
    service.object_documents[execution["output_ref"]] = json.dumps(
        {
            "schema_version": intent_details_policy.COMPANY_ONLY_OUTPUT_SCHEMA,
            "companies": [
                {
                    "company_name": "Acme",
                    "company_website": "https://acme.example.com/",
                    "company_linkedin": "https://linkedin.com/company/acme",
                    "industry": "Software",
                    "employee_count": "51-200",
                    "company_stage": "Series A",
                    "country": "United States",
                    "state": "CA",
                    "intent_details": "Acme announced a product launch.",
                    "intent_signals": [
                        {
                            "matched_icp_signal": 0,
                            "description": "Product launch",
                            "date": "2026-09-01",
                            "url": "https://acme.example.com/launch",
                        }
                    ],
                    "company_stage_evidence": [],
                    "required_attribute": None,
                    "contact": "discarded by V6 normalization",
                }
            ],
        }
    ).encode()

    document = verification._evidence(service, ROUND_ID)

    assert document["durable_outputs"]["execute"]["verified_count"] == 10
    assert document["durable_outputs"]["execute"]["contact_field_count"] == 1
    assert "company_only_output_contains_contacts" in document["proof"]["errors"]


def test_published_evidence_rejects_early_second_batch_and_wrong_high_water():
    service = Service(count=20, parallel=True)
    execution = [run for run in service.store.runs if run["kind"] == "execute"]
    execution[9]["result_doc"]["started_at"] = "2026-09-14T00:00:09Z"
    execution[10]["result_doc"]["started_at"] = "2026-09-14T00:00:09Z"

    document = verification._evidence(service, ROUND_ID)

    assert document["proof"]["complete"] is False
    assert "execution_high_water" in document["proof"]["errors"]
    assert "execution_batch_barrier" in document["proof"]["errors"]


def test_published_evidence_rejects_sequential_first_batch_before_parallel_second():
    service = Service(count=20, parallel=True)
    execution = [run for run in service.store.runs if run["kind"] == "execute"]
    for position in range(10):
        execution[position]["result_doc"]["started_at"] = (
            "2026-09-14T00:00:%02dZ" % position
        )
        execution[position]["result_doc"]["finished_at"] = (
            "2026-09-14T00:00:%02dZ" % (position + 1)
        )

    document = verification._evidence(service, ROUND_ID)

    assert document["execution_timing"][
        "first_batch_concurrency_high_water_lower_bound"
    ] == 1
    assert document["execution_timing"][
        "second_batch_concurrency_high_water_lower_bound"
    ] == 10
    assert "execution_first_batch_high_water" in document["proof"]["errors"]
    assert "execution_second_batch_high_water" not in document["proof"]["errors"]


def test_failed_initial_attempt_keeps_real_first_wave_overlap_in_proof():
    service = Service(count=20, parallel=True)
    execution = [run for run in service.store.runs if run["kind"] == "execute"]
    accepted_retry = execution[0]
    accepted_retry["result_doc"]["started_at"] = "2026-09-14T00:00:10Z"
    accepted_retry["result_doc"]["finished_at"] = "2026-09-14T00:00:20Z"
    for run in execution[10:]:
        run["result_doc"]["started_at"] = "2026-09-14T00:00:20Z"
        run["result_doc"]["finished_at"] = "2026-09-14T00:00:30Z"
    failed_initial = {
        **accepted_retry,
        "run_id": "execute-0-initial-failed",
        "status": "failed",
        "output_ref": "",
        "per_icp_score": None,
        "result_doc": {
            **accepted_retry["result_doc"],
            "terminal_status": "model_error",
            "started_at": "2026-09-14T00:00:00Z",
            "finished_at": "2026-09-14T00:00:10Z",
        },
    }
    service.store.runs.append(failed_initial)

    document = verification._evidence(service, ROUND_ID)

    assert document["proof"] == {"complete": True, "errors": []}
    assert document["execution"]["failed_attempts"] == 1
    assert document["execution_timing"]["failed_attempt_interval_count"] == 1
    assert document["execution_timing"][
        "first_batch_concurrency_high_water_lower_bound"
    ] == 10
    assert document["execution_timing"][
        "second_batch_concurrency_high_water_lower_bound"
    ] == 10


def test_failed_second_batch_attempt_cannot_hide_an_early_batch_start():
    service = Service(count=20, parallel=True)
    accepted_second = next(
        run
        for run in service.store.runs
        if run["kind"] == "execute" and run["icp_position"] == 10
    )
    failed_early = {
        **accepted_second,
        "run_id": "execute-10-initial-failed",
        "status": "failed",
        "output_ref": "",
        "per_icp_score": None,
        "result_doc": {
            **accepted_second["result_doc"],
            "terminal_status": "model_error",
            "started_at": "2026-09-14T00:00:09Z",
            "finished_at": "2026-09-14T00:00:10Z",
            "resource_summary": {
                "web_egress": {
                    "worker_slot": 20,
                    "exit_fingerprint": "exit000000000020",
                }
            },
        },
    }
    service.store.runs.append(failed_early)

    document = verification._evidence(service, ROUND_ID)

    assert document["execution_timing"]["failed_attempt_interval_count"] == 1
    assert document["execution_timing"]["worker_slots"][-1] == 20
    assert (
        document["execution_timing"]["second_batch_earliest_start"]
        == "2026-09-14T00:00:09Z"
    )
    assert document["execution_timing"][
        "second_batch_started_after_first_finished"
    ] is False
    assert "execution_batch_barrier" in document["proof"]["errors"]


def test_round_scope_and_driver_are_strictly_pinned():
    service = Service()
    verification._validate_frozen_round(service, service.store.row)
    advance, reconciliation = verification._tick(service, ROUND_ID)
    assert advance["round_status"] == "published"
    assert reconciliation == {"status": "none"}
    assert service.calls == [
        ("advance", ROUND_ID),
        ("reconcile", ROUND_ID),
    ]
    verified = set()
    verification._verify_host_funding(service, ROUND_ID, verified)
    assert len(verified) == 20

    service.store.row["configuration_doc"]["mode"] = "live"
    with pytest.raises(verification.VerificationError, match="mode"):
        verification._validate_frozen_round(service, service.store.row)

    service.store.row["configuration_doc"]["mode"] = "shadow"
    service.store.row["champion_submission_id"] = "prior-shadow-champion"
    with pytest.raises(verification.VerificationError, match="champion"):
        verification._verify_host_funding(service, ROUND_ID, set())


def test_current_baseline_first_policy_accepts_cutoff_disclosure():
    service = Service()
    configuration = service.store.row["configuration_doc"]
    configuration.pop("parallel_twenty_icp_execution", None)
    configuration["execution_sequence_policy"] = contracts.BASELINE_SCORED_FIRST_POLICY
    configuration["benchmark_disclosure_policy"] = icp_disclosure.CUTOFF_PUBLIC_POLICY
    verification._validate_frozen_round(service, service.store.row)

    for run in service.store.runs:
        if run["kind"] == "execute" and run["icp_position"] == 0:
            run["result_doc"]["finished_at"] = "2026-09-14T00:00:05Z"
        elif run["kind"] == "execute" and run["icp_position"] == 10:
            run["result_doc"]["started_at"] = "2026-09-14T00:00:05Z"
    document = verification._evidence(service, ROUND_ID)
    assert "execution_batch_barrier" not in document["proof"]["errors"]
    assert document["proof"]["complete"] is True, document["proof"]
    assert document["round"]["execution_sequence_policy"] == contracts.BASELINE_SCORED_FIRST_POLICY


@pytest.mark.parametrize("field,value", [
    ("execution_sequence_policy", "unknown_policy"),
    ("benchmark_disclosure_policy", "unknown_policy"),
    ("rewards_enabled", True),
])
def test_current_policy_still_rejects_unknown_or_rewarding_configuration(field, value):
    service = Service()
    configuration = service.store.row["configuration_doc"]
    configuration.pop("parallel_twenty_icp_execution", None)
    configuration["execution_sequence_policy"] = contracts.BASELINE_SCORED_FIRST_POLICY
    configuration["benchmark_disclosure_policy"] = icp_disclosure.CUTOFF_PUBLIC_POLICY
    configuration[field] = value
    with pytest.raises(verification.VerificationError, match=field):
        verification._validate_frozen_round(service, service.store.row)


@pytest.mark.parametrize(
    "round_id",
    (
        "arena-2026-09-14",
        "arena-2026-09-14-PROXY",
        "arena-2026-09-14-proxy-e2e-too-long",
    ),
)
def test_round_id_requires_a_bounded_explicit_suffix(round_id):
    with pytest.raises(verification.VerificationError):
        verification._validate_round_id(round_id)


def test_round_id_accepts_the_operator_suffix():
    assert verification._validate_round_id(ROUND_ID) == ROUND_ID


def _serve_test_runtime(monkeypatch):
    import threading
    import time
    import uvicorn
    waits = []
    servers = []

    class FastEvent:
        def __init__(self):
            self.event = threading.Event()
        def is_set(self):
            return self.event.is_set()
        def set(self):
            self.event.set()
        def wait(self, delay):
            waits.append(delay)
            return self.event.wait(min(delay, 0.001))

    class Server:
        def __init__(self, config):
            self.started = False
            self.should_exit = False
            self.heartbeats = 0
            servers.append(self)
        def run(self):
            self.started = True
            deadline = time.monotonic()+3
            while not self.should_exit and time.monotonic() < deadline:
                self.heartbeats += 1
                time.sleep(0.001)
            assert self.should_exit, 'verification driver did not finish'

    monkeypatch.setattr(verification, 'threading', SimpleNamespace(Event=FastEvent, Thread=threading.Thread))
    monkeypatch.setattr(uvicorn, 'Server', Server)
    monkeypatch.setattr(verification, '_create_or_resume', lambda *_a, **_k: 'existing')
    return servers, waits


@pytest.mark.parametrize('outage_phase', ['tick', 'funding', 'evidence'])
@pytest.mark.parametrize('failure', ['transport', '55P03', '40P01'])
def test_serving_retries_temporary_store_outage_and_resamples_publication(monkeypatch, tmp_path, capsys, outage_phase, failure):
    import httpx
    from lab_arena.store import ArenaStoreUnavailable, PostgrestTransport
    service = Service()
    service.store.row['status'] = 'stage1_scoring'
    servers, waits = _serve_test_runtime(monkeypatch)
    args = SimpleNamespace(round_id=ROUND_ID, port=18792, status_file=tmp_path/'status.json', tick_seconds=5)
    original_evidence = verification._evidence
    original_funding = verification._verify_host_funding
    counts = {'tick': 0, 'funding': 0, 'evidence': 0}
    outages = []

    def unavailable(phase, *, initialization=False):
        counts[phase] += 1
        if phase == outage_phase and not initialization and counts[phase] <= (3 if phase != 'tick' else 2):
            assert servers[0].started and not servers[0].should_exit
            outages.append(phase)
            if failure != 'transport':
                with httpx.Client(transport=httpx.MockTransport(lambda request:
                    httpx.Response(500, json={'code': failure, 'message': 'private-sql-detail'}))) as client:
                    database = PostgrestTransport('https://db.example', service_key='sb_secret_test', http_client=client)
                    database.rpc('lab_arena_transition_round', {})
            raise ArenaStoreUnavailable('private-request-detail-must-not-escape')

    def tick(service, round_id):
        unavailable('tick')
        service.store.row['status'] = 'published'
        return service.advance_round(round_id), service.reconcile_closed_provider_costs()

    def funding(service, round_id, verified):
        unavailable('funding', initialization=not servers)
        return original_funding(service, round_id, verified)

    def evidence(service, round_id):
        unavailable('evidence', initialization=not servers)
        return original_evidence(service, round_id)

    monkeypatch.setattr(verification, '_tick', tick)
    monkeypatch.setattr(verification, '_verify_host_funding', funding)
    monkeypatch.setattr(verification, '_evidence', evidence)
    assert verification._serve(args, service, object()) == 0
    artifact = json.loads(args.status_file.read_text())
    assert artifact['round']['status'] == 'published' and artifact['proof']['complete']
    assert outages == [outage_phase]*2
    assert 5 in waits and 10 in waits
    assert servers[0].heartbeats > 0
    assert all(operation in ('advance', 'reconcile') for operation, _ in service.calls)
    logged = capsys.readouterr().err
    assert 'private-request-detail-must-not-escape' not in logged
    assert 'private-sql-detail' not in logged
    retry_lines = [json.loads(line) for line in logged.splitlines()]
    assert [line['consecutive_failures'] for line in retry_lines] == [1, 2]
    assert all(line['phase'] == outage_phase and line['error_class'] == 'ArenaStoreUnavailable' and line['observed_at'] for line in retry_lines)


def test_serving_keeps_api_available_for_exact_operator_transition_hold_race(monkeypatch, tmp_path, capsys):
    import httpx
    from lab_arena.store import PostgrestTransport

    service = Service()
    service.store.row['status'] = 'stage2_closed'
    servers, _ = _serve_test_runtime(monkeypatch)
    args = SimpleNamespace(round_id=ROUND_ID, port=18792, status_file=tmp_path/'status.json', tick_seconds=5)
    advance = service.advance_round
    attempts = []
    artifacts = []
    write = verification._write_artifact

    def race(round_id):
        attempts.append(round_id)
        assert servers[0].started and not servers[0].should_exit
        if len(attempts) <= 2:
            with httpx.Client(transport=httpx.MockTransport(lambda request:
                httpx.Response(500, json={'code': '55000', 'message': 'lab_arena_round_progression_paused'}))) as client:
                PostgrestTransport('https://db.example', service_key='sb_secret_test', http_client=client).rpc(
                    'lab_arena_open_scoring_v3', {})
        service.store.row['status'] = 'published'
        return advance(round_id)

    def record(path, document):
        artifacts.append(json.loads(json.dumps(document)))
        return write(path, document)

    monkeypatch.setattr(service, 'advance_round', race)
    monkeypatch.setattr(verification, '_write_artifact', record)
    assert verification._serve(args, service, object()) == 0
    paused = [doc for doc in artifacts if doc.get('last_transition', {}).get('status') == 'paused']
    assert len(paused) == 2
    assert all(doc['last_transition'] == {'status': 'paused', 'round_status': 'stage2_closed'}
               and doc['proof']['complete'] is False for doc in paused)
    assert len(attempts) == 3
    assert artifacts[-1]['proof']['complete'] is True
    assert servers[0].heartbeats > 0
    assert 'parallel_round_driver_failed' not in capsys.readouterr().err


@pytest.mark.parametrize('field,value', [
    ('operation', None), ('operation', 'select'),
    ('resource', None), ('resource', 'unknown_rpc'),
    ('resource', 'lab_arena_transition_round'),
    ('http_status', None), ('http_status', 503),
    ('code', None), ('code', '42501'),
])
def test_tick_rejects_operator_hold_message_without_matching_typed_diagnostics(monkeypatch, field, value):
    service = Service()
    diagnostics = dict(operation='rpc', resource='lab_arena_open_scoring_v3', http_status=500, code='55000')
    diagnostics[field] = value
    error = ArenaStoreError(
        'rpc lab_arena_open_scoring_v3 failed: HTTP 500 code=55000 message=lab_arena_round_progression_paused',
        **diagnostics,
    )
    def fail(_round_id):
        raise error
    monkeypatch.setattr(service, 'advance_round', fail)
    with pytest.raises(ArenaStoreError) as raised:
        verification._tick(service, ROUND_ID)
    assert raised.value is error
    assert service.calls == []


@pytest.mark.parametrize('error', [verification.VerificationError('invalid frozen configuration'), ValueError('private unexpected validation error'),
    ArenaStoreError('rpc lab_arena_open_scoring_v3 failed: HTTP 500 code=55000 message=lab_arena_final_baseline_incomplete',
                    operation='rpc', resource='lab_arena_open_scoring_v3', http_status=500, code='55000'),
    ArenaStoreError('rpc lab_arena_open_scoring_v3 failed: HTTP 500 code=55000 message=lab_arena_round_progression_paused unrelated',
                    operation='rpc', resource='lab_arena_open_scoring_v3', http_status=500, code='55000'),
    ArenaStoreError('rpc lab_arena_open_scoring_v3 failed: HTTP 500 code=55000 message=lab_arena_round_progression_paused'),
    ArenaStoreError('rpc lab_arena_transition_round failed: HTTP 500 code=42501 message=private authorization detail'),
    ArenaStoreError('private unknown store detail')])
def test_serving_still_fails_closed_for_permanent_or_unknown_errors(monkeypatch, tmp_path, capsys, error):
    service = Service()
    service.store.row['status'] = 'stage1_scoring'
    servers, _ = _serve_test_runtime(monkeypatch)
    args = SimpleNamespace(round_id=ROUND_ID, port=18792, status_file=tmp_path/'status.json', tick_seconds=5)
    attempts = []
    def fail(*_):
        attempts.append(1)
        raise error
    monkeypatch.setattr(service, 'advance_round', fail)
    assert verification._serve(args, service, object()) == 1
    assert attempts == [1] and servers[0].should_exit
    logged = capsys.readouterr().err
    assert 'parallel round driver failed: '+type(error).__name__ in logged
    assert str(error) not in logged and 'parallel_round_driver_retry' not in logged
    diagnostic = json.loads(logged.splitlines()[0])
    assert diagnostic['event'] == 'parallel_round_driver_failed' and diagnostic['phase'] == 'tick'
    if str(error).startswith('rpc lab_arena_transition_round'):
        assert diagnostic['rpc'] == 'lab_arena_transition_round'
        assert diagnostic['http_status'] == 500 and diagnostic['sqlstate'] == '42501'
        assert 'private authorization detail' not in logged
    elif str(error).startswith('rpc lab_arena_open_scoring_v3'):
        assert diagnostic['rpc'] == 'lab_arena_open_scoring_v3'
        assert diagnostic['http_status'] == 500 and diagnostic['sqlstate'] == '55000'
    else:
        assert 'rpc' not in diagnostic and 'sqlstate' not in diagnostic
