"""Retired idle review workers avoid repeating the full active-round scan."""

from types import SimpleNamespace

import pytest

from lab_arena import service as service_module
from lab_arena.service import ArenaService


class _Clock:
    def __init__(self):
        self.now = 0.0

    def monotonic(self):
        return self.now


class _Store:
    def __init__(self, round_pages=None, reward_start=101):
        self._transport = object()
        self.round_pages = list(round_pages or [])
        self.round_reads = 0
        self.submission_reads = 0
        self.reward_reads = 0
        self.pinned_reads = 0
        self.reward_start = reward_start

    def list_rounds(self, **_kwargs):
        self.round_reads += 1
        if self.round_pages:
            page = self.round_pages.pop(0)
            if isinstance(page, Exception):
                raise page
            return page
        return []

    def list_submissions(self, *_args, **_kwargs):
        self.submission_reads += 1
        return []

    def get_round(self, _round_id):
        self.pinned_reads += 1
        return None

    def collection_reward_start_epoch(self):
        self.reward_reads += 1
        if isinstance(self.reward_start, Exception):
            raise self.reward_start
        return self.reward_start


def _service(store, clock):
    service = ArenaService.__new__(ArenaService)
    service._config = SimpleNamespace(
        mode="live", network_name="finney", netuid=71, pinned_round_id=None,
        collection_emission_valuation=lambda _block: {}, code_reviewer=object(),
    )
    service._store = store
    service._round_needs_active_poll = lambda _row, public_only=False: True
    service._round = lambda _round_id: {
        "round_id": "retired-test-round", "status": "scoring",
        "configuration_doc": {"mode": "live"},
    }
    return service


def test_retired_empty_review_scan_rechecks_at_sixty_seconds(monkeypatch):
    clock = _Clock()
    monkeypatch.setattr(service_module, "time", SimpleNamespace(monotonic=clock.monotonic))
    store = _Store()
    service = _service(store, clock)

    for _ in range(12):
        assert service.review_pending_submissions() == {"reviewed": 0}
        clock.now += 5

    # A confirmed idle retirement should turn twelve five-second full scans
    # into the initial scan plus one empty confirmation.
    assert store.round_reads == 2
    assert store.reward_reads == 1

    assert service.review_pending_submissions() == {"reviewed": 0}
    assert store.round_reads == 4
    assert store.reward_reads == 2


def test_active_rounds_do_not_probe_retirement_or_cache(monkeypatch):
    clock = _Clock()
    monkeypatch.setattr(service_module, "time", SimpleNamespace(monotonic=clock.monotonic))
    active = {
        "round_id": "retired-test-round", "status": "scoring",
        "configuration_doc": {"mode": "live"},
    }
    store = _Store(round_pages=[[active]])
    service = _service(store, clock)

    assert service.review_pending_submissions() == {"reviewed": 0}

    assert store.round_reads == 1
    assert store.reward_reads == 0
    assert store.submission_reads == 2
    assert service._review_idle_scan is None


def test_only_an_exact_empty_list_can_set_the_hint(monkeypatch):
    clock = _Clock()
    monkeypatch.setattr(service_module, "time", SimpleNamespace(monotonic=clock.monotonic))
    store = _Store()
    service = _service(store, clock)
    service.active_rounds = lambda: ()

    assert service.review_pending_submissions() == {"reviewed": 0}

    assert store.reward_reads == 0
    assert service._review_idle_scan is None


@pytest.mark.parametrize("reward_start", [None, RuntimeError("temporary marker failure")])
def test_missing_or_failed_retirement_probe_keeps_empty_scan_success_and_retries(
    monkeypatch, reward_start,
):
    clock = _Clock()
    monkeypatch.setattr(service_module, "time", SimpleNamespace(monotonic=clock.monotonic))
    store = _Store(reward_start=reward_start)
    service = _service(store, clock)

    assert service.review_pending_submissions() == {"reviewed": 0}
    clock.now += 5
    assert service.review_pending_submissions() == {"reviewed": 0}

    assert store.round_reads == 2
    assert store.reward_reads == 2
    assert service._review_idle_scan is None


def test_active_round_appearing_during_confirmation_is_processed(monkeypatch):
    clock = _Clock()
    monkeypatch.setattr(service_module, "time", SimpleNamespace(monotonic=clock.monotonic))
    active = {
        "round_id": "retired-test-round", "status": "scoring",
        "configuration_doc": {"mode": "live"},
    }
    store = _Store(round_pages=[[], [active]])
    service = _service(store, clock)

    assert service.review_pending_submissions() == {"reviewed": 0}

    assert store.round_reads == 2
    assert store.reward_reads == 1
    assert store.submission_reads == 2
    assert service._review_idle_scan is None


@pytest.mark.parametrize("field", [
    "mode", "network_name", "netuid", "pinned_round_id",
    "collection_emission_valuation",
])
def test_idle_hint_is_discarded_when_mutable_config_scope_changes(monkeypatch, field):
    clock = _Clock()
    monkeypatch.setattr(service_module, "time", SimpleNamespace(monotonic=clock.monotonic))
    store = _Store()
    service = _service(store, clock)
    assert service.review_pending_submissions() == {"reviewed": 0}
    config = service._config
    if field == "mode":
        config.mode = "test"
    elif field == "network_name":
        config.network_name = "testnet"
    elif field == "netuid":
        config.netuid = 72
    elif field == "pinned_round_id":
        config.pinned_round_id = "changed-round"
    else:
        config.collection_emission_valuation = None
    clock.now += 5
    assert service.review_pending_submissions() == {"reviewed": 0}

    assert store.round_reads + store.pinned_reads > 2
    if field == "pinned_round_id":
        assert store.reward_reads == 2
        assert service._review_idle_scan[1][5] == "changed-round"
    else:
        assert store.reward_reads == 1
        assert service._review_idle_scan is None


def test_idle_hint_is_discarded_when_store_changes(monkeypatch):
    clock = _Clock()
    monkeypatch.setattr(service_module, "time", SimpleNamespace(monotonic=clock.monotonic))
    original_store = _Store()
    service = _service(original_store, clock)
    assert service.review_pending_submissions() == {"reviewed": 0}

    replacement_store = _Store()
    service._store = replacement_store
    clock.now += 5
    assert service.review_pending_submissions() == {"reviewed": 0}

    assert original_store.round_reads == 2
    assert replacement_store.round_reads == 2
    assert replacement_store.reward_reads == 1
    assert service._review_idle_scan[1][1] is replacement_store


def test_ordinary_scope_never_probes_or_caches_retirement(monkeypatch):
    clock = _Clock()
    monkeypatch.setattr(service_module, "time", SimpleNamespace(monotonic=clock.monotonic))
    store = _Store()
    service = _service(store, clock)
    service._config = SimpleNamespace(
        mode="live", network_name="finney", netuid=72, pinned_round_id=None,
        collection_emission_valuation=lambda _block: {}, code_reviewer=object(),
    )

    for _ in range(3):
        assert service.review_pending_submissions() == {"reviewed": 0}
        clock.now += 5

    assert store.round_reads == 3
    assert store.reward_reads == 0
    assert service._review_idle_scan is None


def test_active_round_is_found_at_idle_hint_expiry(monkeypatch):
    clock = _Clock()
    monkeypatch.setattr(service_module, "time", SimpleNamespace(monotonic=clock.monotonic))
    active = {
        "round_id": "retired-test-round", "status": "scoring",
        "configuration_doc": {"mode": "live"},
    }
    store = _Store(round_pages=[[], [], [active]])
    service = _service(store, clock)
    assert service.review_pending_submissions() == {"reviewed": 0}
    assert store.round_reads == 2

    clock.now += 60
    assert service.review_pending_submissions() == {"reviewed": 0}

    assert store.round_reads == 3
    assert store.reward_reads == 1
    assert store.submission_reads == 2
    assert service._review_idle_scan is None


def test_original_active_round_read_failure_still_propagates(monkeypatch):
    clock = _Clock()
    monkeypatch.setattr(service_module, "time", SimpleNamespace(monotonic=clock.monotonic))
    store = _Store()
    store.list_rounds = lambda **_kwargs: (_ for _ in ()).throw(RuntimeError("round scan failed"))
    service = _service(store, clock)

    try:
        service.review_pending_submissions()
    except RuntimeError as exc:
        assert str(exc) == "round scan failed"
    else:
        raise AssertionError("active-round scan failure was swallowed")

    assert store.reward_reads == 0


def test_confirmation_active_round_read_failure_still_propagates(monkeypatch):
    clock = _Clock()
    monkeypatch.setattr(service_module, "time", SimpleNamespace(monotonic=clock.monotonic))
    store = _Store(round_pages=[[], RuntimeError("confirmation scan failed")])
    service = _service(store, clock)

    with pytest.raises(RuntimeError, match="confirmation scan failed"):
        service.review_pending_submissions()

    assert store.round_reads == 2
    assert store.reward_reads == 1
    assert service._review_idle_scan is None
