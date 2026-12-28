"""Synthetic private-ledger initialization and fail-closed checks."""

import os
import sqlite3

import pytest

from tools.miner_training import evaluation, funding, shadow


@pytest.fixture
def ledger(tmp_path, monkeypatch):
    folder = tmp_path / "saved"
    folder.mkdir(mode=0o700)
    monkeypatch.setattr(shadow, "SPOOL", folder)
    return folder / "sales.sqlite"


def test_empty_ledger_is_not_implicitly_initialized(ledger):
    ledger.touch(mode=0o600)
    with pytest.raises((ValueError, sqlite3.DatabaseError)):
        with funding.journal():
            pytest.fail("an empty ledger must not admit work")
    assert ledger.stat().st_size == 0


def test_missing_table_is_not_silently_recreated(ledger):
    ledger.touch(mode=0o600)
    with sqlite3.connect(ledger) as db:
        db.execute("CREATE TABLE holds (id TEXT PRIMARY KEY, lease TEXT UNIQUE, plan TEXT UNIQUE, "
                   "grant_json TEXT, queue TEXT, final TEXT)")
    with pytest.raises((ValueError, sqlite3.DatabaseError)):
        with funding.journal():
            pytest.fail("a damaged ledger must not admit work")
    with sqlite3.connect(ledger) as db:
        assert db.execute("SELECT name FROM sqlite_master WHERE name='used'").fetchone() is None


def test_explicit_initialization_is_one_time_and_preserves_evidence(ledger, capsys):
    with pytest.raises(FileNotFoundError):
        with funding.journal():
            pytest.fail("missing ledger must not be created")
    evaluation.main(["init-journal"])
    assert '"authorized": false' in capsys.readouterr().out
    assert ledger.stat().st_mode & 0o077 == 0
    with funding.journal() as db:
        db.execute("INSERT INTO used VALUES ('original', 'owner')")
    before = ledger.read_bytes()
    with pytest.raises(FileExistsError):
        funding.init_journal()
    assert ledger.read_bytes() == before
    with funding.journal() as db:
        assert db.execute("SELECT * FROM used").fetchall() == [('original', 'owner')]


def test_incomplete_legacy_ledger_requires_review(ledger):
    ledger.touch(mode=0o600)
    with sqlite3.connect(ledger) as db:
        for name in ("holds", "used"):
            db.execute(funding._SCHEMA[name])
        db.execute("INSERT INTO used VALUES ('legacy', 'original')")
    with pytest.raises(ValueError, match="invalid ledger schema"):
        with funding.journal():
            pytest.fail("incomplete ledger must not admit work")
    with sqlite3.connect(ledger) as db:
        assert db.execute("SELECT * FROM used").fetchall() == [("legacy", "original")]


def test_existing_complete_legacy_ledger_remains_usable(ledger):
    ledger.touch(mode=0o600)
    # Definitions emitted by the previous journal and champion code.
    with sqlite3.connect(ledger) as db:
        for definition in (
            "holds (id TEXT PRIMARY KEY, lease TEXT UNIQUE, plan TEXT UNIQUE, grant_json TEXT, queue TEXT, final TEXT)",
            "used (ref TEXT PRIMARY KEY, owner TEXT)",
            "champion_events (previous TEXT PRIMARY KEY, digest TEXT UNIQUE, record TEXT NOT NULL)",
            "retired (id TEXT PRIMARY KEY)",
            "champion_registry (identity TEXT PRIMARY KEY, owner TEXT NOT NULL, cumulative INTEGER NOT NULL)",
            "champion_launches (reservation TEXT PRIMARY KEY, digest TEXT UNIQUE NOT NULL, record TEXT NOT NULL)",
            "champion_sources (reservation TEXT PRIMARY KEY, parent TEXT NOT NULL, directory TEXT NOT NULL, "
            "lease TEXT NOT NULL, adapter TEXT NOT NULL)",
        ):
            db.execute("CREATE TABLE IF NOT EXISTS " + definition)
        db.execute("INSERT INTO used VALUES ('legacy', 'original')")
    with funding.journal() as db:
        assert db.execute("SELECT * FROM used").fetchall() == [('legacy', 'original')]


@pytest.mark.parametrize("table", ["holds", "used", "champion_events", "retired", "champion_registry",
                                   "champion_launches", "champion_sources"])
def test_missing_table_is_never_recreated(ledger, table):
    funding.init_journal()
    with sqlite3.connect(ledger) as db:
        db.execute(f"DROP TABLE {table}")
    with pytest.raises(ValueError, match="invalid ledger schema"):
        with funding.journal():
            pytest.fail("damaged schema must not admit work")
    with sqlite3.connect(ledger) as db:
        assert db.execute("SELECT name FROM sqlite_master WHERE name=?", (table,)).fetchone() is None


@pytest.mark.parametrize("damage", ["corrupt", "constraints", "trigger"])
def test_corrupt_or_altered_schema_is_rejected(ledger, damage):
    funding.init_journal()
    if damage == "corrupt":
        ledger.write_bytes(b"not a sqlite database")
    else:
        with sqlite3.connect(ledger) as db:
            if damage == "constraints":
                db.execute("DROP TABLE used")
                db.execute("CREATE TABLE used (ref TEXT, owner TEXT)")
            else:
                db.execute("CREATE TRIGGER extra AFTER INSERT ON used BEGIN DELETE FROM used; END")
    with pytest.raises((ValueError, sqlite3.DatabaseError)):
        with funding.journal():
            pytest.fail("damaged ledger must not admit work")


@pytest.mark.parametrize("kind", ["symlink", "hardlink", "public", "empty"])
def test_init_never_overwrites_existing_path_and_journal_checks_permissions(ledger, kind):
    if kind in ("symlink", "hardlink"):
        other = ledger.parent / "other"
        other.write_bytes(b"original")
        other.chmod(0o600)
        if kind == "symlink":
            ledger.symlink_to(other)
        else:
            os.link(other, ledger)
    elif kind == "public":
        funding.init_journal()
        ledger.chmod(0o644)
    else:
        ledger.touch(mode=0o600)
    before = ledger.read_bytes()
    with pytest.raises(FileExistsError):
        funding.init_journal()
    with pytest.raises(ValueError, match="invalid ledger"):
        with funding.journal():
            pytest.fail("untrusted ledger must not admit work")
    assert ledger.read_bytes() == before
