"""Shared disposable PostgreSQL fixture for migration contract tests."""
from __future__ import annotations
import shutil
import socket
import subprocess
import time
from pathlib import Path
from uuid import uuid4
import pytest
ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
DOCKER = shutil.which("docker")
STARTUP_SECONDS = 45
CONNECTION_GRACE_SECONDS = 15
CONNECT_TIMEOUT_SECONDS = 2

def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.bind(("127.0.0.1", 0))
        return int(listener.getsockname()[1])


def _remove_container(container):
    # A busy runner can take over 20 s to remove a container; allow the same
    # 60 s the harness gives `docker run` so teardown does not error a passed test.
    subprocess.run(
        [str(DOCKER), "rm", "--force", container],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )


def _database_with_migrations(migrations, *, setup_sql="", image="postgres:15", network=None):
    if DOCKER is None:
        pytest.skip("Docker is unavailable for the Docker-only migration harness")
    psycopg2 = pytest.importorskip("psycopg2")
    port = _free_port()
    container = "migration-contract-%s" % uuid4().hex[:12]
    started = False
    try:
        result = subprocess.run(
            [
                str(DOCKER),
                "run",
                "--rm",
                "--detach",
                "--name",
                container,
                *(["--network", network, "--network-alias", "database"] if network else []),
                "--env",
                "POSTGRES_PASSWORD=postgres",
                "--publish",
                "127.0.0.1:%d:5432" % port,
                image,
            ],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        if result.returncode != 0:
            pytest.skip("PostgreSQL container could not start: %s" % result.stderr[-300:])
        started = True
        dsn = {
            "host": "127.0.0.1",
            "port": port,
            "user": "postgres",
            "password": "postgres",
            "dbname": "postgres",
        }
        # The authenticated TCP connection is both the readiness check and the
        # connection used for migrations. Keep the startup and connection grace
        # periods while avoiding a Docker exec on every poll.
        connect_deadline = time.monotonic() + STARTUP_SECONDS + CONNECTION_GRACE_SECONDS
        delay = 0.25
        while True:
            try:
                connection = psycopg2.connect(**dsn, connect_timeout=CONNECT_TIMEOUT_SECONDS)
                break
            except psycopg2.OperationalError as exc:
                remaining = connect_deadline - time.monotonic()
                if remaining <= 0:
                    pytest.fail("PostgreSQL container did not become ready: %s" % exc)
                time.sleep(min(delay, remaining))
                # Keep fast starts responsive without hammering a busy runner.
                if remaining < STARTUP_SECONDS + CONNECTION_GRACE_SECONDS - 2:
                    delay = min(1.0, 2 * delay)
        try:
            connection.autocommit = True
            with connection.cursor() as cursor:
                cursor.execute(
                    """
                    CREATE SCHEMA IF NOT EXISTS extensions;
                    CREATE EXTENSION IF NOT EXISTS pgcrypto WITH SCHEMA extensions;
                    CREATE ROLE anon NOLOGIN;
                    CREATE ROLE authenticated NOLOGIN;
                    CREATE ROLE service_role NOLOGIN;
                    """
                )
                if setup_sql:
                    cursor.execute(setup_sql)
                for migration in migrations:
                    cursor.execute((SCRIPTS / migration).read_text(encoding="utf-8"))
        finally:
            connection.close()
        yield psycopg2, dsn
    finally:
        if started:
            _remove_container(container)
