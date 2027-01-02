"""The disposable migration harness waits on the connection it will actually use."""
from types import SimpleNamespace

import pytest

from tests import postgres_migration_harness as harness


class ServerStarting(Exception):
    pass


def fake_postgres(monkeypatch, *, failures=0, migration_error=False):
    clock = SimpleNamespace(now=0.0)
    commands, attempts, queries = [], [], []
    clock_api = SimpleNamespace(
        monotonic=lambda: clock.now,
        sleep=lambda seconds: setattr(clock, "now", clock.now + seconds),
    )

    def docker(args, **kwargs):
        commands.append(args)
        assert args[1] in ("run", "rm"), "readiness must not invoke docker exec"
        return SimpleNamespace(returncode=0, stderr="")

    class Cursor:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def execute(self, sql):
            queries.append(sql)
            if migration_error and sql == "migration SQL":
                raise ValueError("migration failed")

    class Connection:
        autocommit = False
        closed = False

        def cursor(self):
            return Cursor()

        def close(self):
            self.closed = True

    connection = Connection()

    def connect(**kwargs):
        attempts.append(kwargs)
        if len(attempts) <= failures:
            raise ServerStarting("not ready")
        return connection

    driver = SimpleNamespace(connect=connect, OperationalError=ServerStarting)
    monkeypatch.setattr(harness, "DOCKER", "/usr/bin/docker")
    monkeypatch.setattr(harness, "_free_port", lambda: 15432)
    monkeypatch.setattr(harness, "time", clock_api)
    monkeypatch.setattr(harness.subprocess, "run", docker)
    monkeypatch.setattr(harness.pytest, "importorskip", lambda name: driver)
    return clock, commands, attempts, queries, connection


@pytest.mark.parametrize("failures", [0, 3, 55])
def test_authenticated_readiness_runs_migrations_without_docker_exec(monkeypatch, tmp_path, failures):
    (tmp_path / "migration.sql").write_text("migration SQL", encoding="utf-8")
    monkeypatch.setattr(harness, "SCRIPTS", tmp_path)
    clock, commands, attempts, queries, connection = fake_postgres(monkeypatch, failures=failures)
    database = harness._database_with_migrations(("migration.sql",), setup_sql="setup SQL")
    driver, dsn = next(database)
    assert dsn == dict(host="127.0.0.1", port=15432, user="postgres", password="postgres", dbname="postgres")
    assert len(attempts) == failures + 1
    assert all(0 < attempt["connect_timeout"] <= 2 for attempt in attempts)
    assert all(attempt["host"] == "127.0.0.1" and attempt["port"] == 15432 for attempt in attempts)
    assert queries[-2:] == ["setup SQL", "migration SQL"]
    assert connection.autocommit and connection.closed
    assert len(commands) == 1
    database.close()
    assert [command[1] for command in commands] == ["run", "rm"]
    assert commands[0][commands[0].index("--publish") + 1] == "127.0.0.1:15432:5432"


def test_readiness_timeout_removes_container(monkeypatch):
    clock, commands, attempts, queries, _ = fake_postgres(monkeypatch, failures=1000)
    database = harness._database_with_migrations(())
    with pytest.raises(pytest.fail.Exception, match="did not become ready"):
        next(database)
    assert 45 <= clock.now <= 60
    assert 0 < len(attempts) < 80 and not queries
    assert [command[1] for command in commands] == ["run", "rm"]


def test_migration_failure_closes_connection_and_removes_container(monkeypatch, tmp_path):
    (tmp_path / "migration.sql").write_text("migration SQL", encoding="utf-8")
    monkeypatch.setattr(harness, "SCRIPTS", tmp_path)
    _, commands, _, _, connection = fake_postgres(monkeypatch, migration_error=True)
    with pytest.raises(ValueError, match="migration failed"):
        next(harness._database_with_migrations(("migration.sql",)))
    assert connection.closed
    assert [command[1] for command in commands] == ["run", "rm"]
