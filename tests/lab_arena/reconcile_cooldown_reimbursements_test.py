from datetime import datetime, timedelta, timezone

import pytest
import scripts.reconcile_cooldown_reimbursements as cli

from scripts.reconcile_cooldown_reimbursements import (
    MAX_WINDOW,
    build_parser,
    candidate_pages,
    parse_utc,
    record_reimbursements,
    reconcile,
    verify,
    window,
)
def test_parse_utc_requires_explicit_utc():
    assert parse_utc("2026-12-04T17:40:00Z").tzinfo == timezone.utc
    with pytest.raises(Exception):
        parse_utc("2026-12-04T17:40:00")


def test_window_is_positive_and_bounded():
    start = datetime(2026, 12, 4, 17, 40, tzinfo=timezone.utc)
    assert window(start, start + timedelta(minutes=5)) == (
        start,
        start + timedelta(minutes=5),
    )
    with pytest.raises(ValueError):
        window(start, start)
    with pytest.raises(ValueError):
        window(start, start + MAX_WINDOW + timedelta(seconds=1))


@pytest.mark.parametrize(
    ("cause", "eligible"),
    [
        ("CollectionRouteBackoff", True),
        ("CollectionCallError", True),
        ("TimeoutError", False),
    ],
)
def test_verify_returns_only_pinned_system_interruptions(monkeypatch, cause, eligible):
    expected = "sha256:" + "b" * 64
    monkeypatch.setattr(
        "scripts.reconcile_cooldown_reimbursements.cooldown_interruption_cause",
        lambda objects, batch, job, digest: (
            cause if eligible and digest == expected else None
        ),
    )
    objects = object()
    row = (
        datetime(2026, 12, 4, 17, 40, tzinfo=timezone.utc),
        "job-" + cause,
        "pool-" + "b" * 64,
        expected,
    )
    rows = [row]
    if eligible:
        rows.append((*row[:3], "sha256:" + "0" * 64))
    result = verify(objects, rows, workers=1)
    assert bool(result) is eligible
    assert len(result) == int(eligible)
    if eligible:
        assert result[0]["proof"] == expected
        assert result[0]["cause"] == cause


class FakeCursor:
    def __init__(self, result):
        self.result = result
        self.calls = []

    def execute(self, query, params=None):
        self.calls.append((query, params))

    def fetchone(self):
        return (self.result,)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False


class FakeDatabase:
    def __init__(self, result):
        self.cursor_instance = FakeCursor(result)

    def cursor(self):
        return self.cursor_instance

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False


class PagingCursor(FakeCursor):
    def __init__(self, pages):
        super().__init__(None)
        self.pages = iter(pages)

    def fetchall(self):
        return next(self.pages)


class PagingDatabase(FakeDatabase):
    def __init__(self, pages):
        self.cursor_instance = PagingCursor(pages)


def test_reconcile_preview_uses_canonical_read_only_rpc(monkeypatch):
    expected = "sha256:" + "a" * 64
    monkeypatch.setattr(
        "scripts.reconcile_cooldown_reimbursements.cooldown_interruption_cause",
        lambda objects, batch, job, digest: (
            "CollectionRouteBackoff" if digest == expected else None
        ),
    )
    objects = object()
    database = FakeDatabase(
        {
            "recorded": 0,
            "reimbursed": 0,
            "already_recorded": 0,
            "skipped": 0,
            "eligible": 1,
            "known_microusd": 123,
            "amount_microusd": 456,
            "unpriced_calls": 2,
            "source_epoch": 99,
        }
    )
    monkeypatch.setattr(
        "scripts.reconcile_cooldown_reimbursements.candidate_pages",
        lambda db, since, until: iter(
            [
                [
                    (
                        datetime(2026, 12, 4, 17, 40, tzinfo=timezone.utc),
                        "original-job",
                        "pool-" + "a" * 64,
                        expected,
                    )
                ]
            ]
        ),
    )
    result = reconcile(
        database,
        objects,
        datetime(2026, 12, 4, 17, 40, tzinfo=timezone.utc),
        datetime(2026, 12, 4, 17, 45, tzinfo=timezone.utc),
        apply=False,
        workers=1,
    )
    assert result["verified"] == 1
    assert result["recorded"] == 0
    assert result["database"] == {
        "recorded": 0,
        "reimbursed": 0,
        "already_recorded": 0,
        "skipped": 0,
        "eligible": 1,
        "known_microusd": 123,
        "amount_microusd": 456,
        "unpriced_calls": 2,
    }
    assert database.cursor_instance.calls
    assert database.cursor_instance.calls[-1][0] == (
        "SELECT public.collection_reimburse_verified_interruption_v1(%s,%s)"
    )
    assert database.cursor_instance.calls[-1][1][1] is False


def test_candidate_pages_is_bounded_and_keyset_paginated():
    start = datetime(2026, 12, 4, 17, 40, tzinfo=timezone.utc)
    first = (start, "00000000-0000-0000-0000-000000000001", "batch-a", "sha256:" + "a" * 64)
    second = (start + timedelta(seconds=1), "00000000-0000-0000-0000-000000000002", "batch-b", "sha256:" + "b" * 64)
    database = PagingDatabase([[first], [second], []])
    pages = list(candidate_pages(database, start, start + timedelta(minutes=5)))
    assert pages == [[first], [second]]
    selects = [query for query, _ in database.cursor_instance.calls if query.lstrip().startswith("SELECT")]
    assert len(selects) == 3
    assert "j.created_at >= %s AND j.created_at < %s" in selects[0]
    assert "(j.created_at,j.job_id) > (%s,%s::uuid)" in selects[1]


def test_apply_accepts_multiple_receipts_for_one_proof():
    database = FakeDatabase(
        {"recorded": 2, "eligible": 1, "amount_microusd": 456}
    )
    recorded, result = record_reimbursements(
        database,
        [{"job": "private", "batch": "private", "proof": "sha256:" + "a" * 64,
          "cause": "CollectionRouteBackoff"}],
        apply=True,
    )
    assert recorded == 2
    assert result == {"recorded": 2, "eligible": 1, "amount_microusd": 456}


def test_parser_requires_bounded_window():
    with pytest.raises(SystemExit):
        build_parser().parse_args([])


def test_parser_accepts_approved_admin_profile():
    args = build_parser().parse_args(
        [
            "--since", "2026-12-04T17:40:00Z",
            "--local-port", "5432",
            "--ca-file", "ca.pem",
            "--aws-profile", "leadpoet-admin",
        ]
    )
    assert args.aws_profile == "leadpoet-admin"


def test_main_passes_selected_profile_to_gateway_and_owner_connection(monkeypatch, capsys):
    calls = {}

    class Session:
        def client(self, service, config=None):
            calls["client"] = service
            return object()

    class Database:
        def close(self):
            calls["closed"] = True

    def gateway(*, profile):
        calls["gateway_profile"] = profile
        return Session()

    monkeypatch.setattr(cli, "gateway_iam_session", gateway)
    monkeypatch.setattr(cli, "S3ObjectStore", lambda *args, **kwargs: object())
    monkeypatch.setattr(
        cli,
        "connect",
        lambda local_port, ca_file, *, profile: calls.update(
            {"connect_profile": profile}
        ) or Database(),
    )
    monkeypatch.setattr(cli, "reconcile", lambda *args, **kwargs: {"ok": True})

    cli.main(
        [
            "--since", "2026-12-04T17:40:00Z",
            "--until", "2026-12-04T17:45:00Z",
            "--local-port", "5432",
            "--ca-file", "ca.pem",
            "--aws-profile", "leadpoet-admin",
        ]
    )
    assert calls == {
        "gateway_profile": "leadpoet-admin",
        "client": "s3",
        "connect_profile": "leadpoet-admin",
        "closed": True,
    }
    assert capsys.readouterr().out.strip() == '{"ok": true}'
