"""The paid E2E keeps a real database and object checkpoint across export interruption."""

import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from lab_arena import contracts
from scripts import verify_arena_full_thinking_e2e as e2e
from tests.lab_arena.lab_arena_pg_harness import database_with_lab_arena_migration


class _Evidence:
    def __init__(self):
        self.events = []

    def add(self, event, **fields):
        self.events.append((event, fields))


def _version_tools(directory, major):
    directory.mkdir()
    for name in ("pg_dump", "pg_restore"):
        tool = directory / name
        tool.write_text(f"#!/bin/sh\necho '{name} (PostgreSQL) {major}.1'\n", encoding="utf-8")
        tool.chmod(0o755)


def test_dump_tools_reject_older_path_binary_for_newer_server(tmp_path, monkeypatch):
    older = tmp_path / "pg15"
    _version_tools(older, 15)
    monkeypatch.delenv("LAB_ARENA_PG_BINDIR", raising=False)
    monkeypatch.setenv("PATH", str(older))
    monkeypatch.setattr(Path, "glob", lambda _path, _pattern: iter(()))
    with pytest.raises(ValueError, match="PostgreSQL 17"):
        e2e._local_pg_dump_tools(17)


def test_dump_tools_select_matching_server_version(tmp_path, monkeypatch):
    monkeypatch.delenv("LAB_ARENA_PG_BINDIR", raising=False)
    older, matching = tmp_path / "pg15", tmp_path / "pg17"
    _version_tools(older, 15)
    _version_tools(matching, 17)
    assert e2e._local_pg_dump_tools(17, candidates=(older, matching)) == (
        matching / "pg_dump", matching / "pg_restore")
    monkeypatch.setenv("LAB_ARENA_PG_BINDIR", str(older))
    with pytest.raises(ValueError, match="configured PostgreSQL tools"):
        e2e._local_pg_dump_tools(17, candidates=(matching,))


def test_checkpoint_preserves_empty_and_multichunk_objects(tmp_path):
    root = tmp_path / "objects"
    root.mkdir()
    data = {"empty": b"", "nested/blob": bytes(range(256)) * 4096 + b"tail"}
    for ref, body in data.items():
        source = root / ref
        source.parent.mkdir(exist_ok=True)
        source.write_bytes(body)
    harness = SimpleNamespace(round_id="round-local", objects_root=root)
    output = e2e._preserve_object_store(harness, tmp_path / "snapshot.json")
    assert json.loads((output / "_manifest.json").read_text()) == [
        {"ref": ref, "sha256": contracts.hash_bytes(body), "bytes": len(body)}
        for ref, body in data.items()
    ]
    for ref, body in data.items():
        assert (output / ref).read_bytes() == body
        assert (output / ref).stat().st_mode & 0o077 == 0


def test_interrupted_object_read_leaves_no_partial_copy_or_manifest(tmp_path, monkeypatch):
    from io import BytesIO

    class Interrupted(BytesIO):
        def read(self, size=-1):
            if self.tell():
                raise KeyboardInterrupt
            return super().read(size)

    root = tmp_path / "objects"
    root.mkdir()
    source = root / "receipt"
    source.write_bytes(b"original")
    harness = SimpleNamespace(round_id="local", objects_root=root)
    with monkeypatch.context() as guard:
        guard.setattr(Path, "open", lambda path, mode: Interrupted(b"partial"))
        with pytest.raises(KeyboardInterrupt):
            e2e._preserve_object_store(harness, tmp_path / "report.json")
    assert source.read_bytes() == b"original"
    assert not list((tmp_path / "report-objects-local").iterdir())


def test_checkpoint_is_restorable_after_export_keyboard_interrupt(tmp_path, monkeypatch):
    monkeypatch.setenv("LAB_ARENA_PG_LOCAL", "1")
    database = database_with_lab_arena_migration(())
    try:
        psycopg2, dsn = next(database)
        with psycopg2.connect(**dsn) as connection, connection.cursor() as cursor:
            cursor.execute("CREATE TABLE checkpoint_probe (value integer NOT NULL)")
            cursor.execute("INSERT INTO checkpoint_probe VALUES (37)")
        objects_root = tmp_path / "working-objects"
        objects_root.mkdir()
        (objects_root / "receipt.json").write_text('{"run":"accepted"}', encoding="utf-8")
        harness = SimpleNamespace(round_id="round-local", objects_root=objects_root)
        report = tmp_path / "evidence-private-ledger.json"
        evidence = _Evidence()
        with psycopg2.connect(**dsn) as connection, connection.cursor() as cursor:
            cursor.execute("SHOW server_version_num")
            server_major = int(cursor.fetchone()[0]) // 10000
        pg_tools = e2e._local_pg_dump_tools(server_major)

        with monkeypatch.context() as guard:
            guard.setattr(Path, "read_bytes", lambda path: pytest.fail(f"whole-file read of {path.name}"))
            checkpoint = e2e._preserve_checkpoint(harness, report, dsn, evidence, pg_tools)
        monkeypatch.setattr(e2e.training_reader, "export_run", lambda *_: (_ for _ in ()).throw(KeyboardInterrupt))
        with pytest.raises(KeyboardInterrupt):
            e2e.training_reader.export_run(None, None, "run-local")

        dump = Path(checkpoint["database_path"])
        assert dump.is_file() and dump.stat().st_size
        assert contracts.hash_bytes(dump.read_bytes()) == checkpoint["database_sha256"]
        restore_dsn = {**dsn, "dbname": "checkpoint_restore"}
        connection = psycopg2.connect(**dsn)
        connection.autocommit = True
        try:
            with connection.cursor() as cursor:
                cursor.execute("CREATE DATABASE checkpoint_restore")
        finally:
            connection.close()
        subprocess.run(
            [str(pg_tools[1]), "-h", str(dsn["host"]),
             "-p", str(dsn["port"]), "-U", str(dsn["user"]),
             "-d", restore_dsn["dbname"], str(dump)],
            capture_output=True, text=True, check=True)
        with psycopg2.connect(**restore_dsn) as connection, connection.cursor() as cursor:
            cursor.execute("SELECT value FROM checkpoint_probe")
            assert cursor.fetchall() == [(37,)]
        objects = Path(checkpoint["object_path"])
        manifest = json.loads((objects / "_manifest.json").read_text())
        assert manifest == [{"ref": "receipt.json", "sha256": contracts.hash_bytes(
            b'{"run":"accepted"}'), "bytes": len(b'{"run":"accepted"}')}]
        assert (objects / "receipt.json").read_bytes() == b'{"run":"accepted"}'
        assert any(event == "private_resume_checkpoint" for event, _ in evidence.events)
    finally:
        database.close()
