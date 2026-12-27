"""Shared disposable PostgreSQL fixture for migration contract tests."""
from __future__ import annotations
import os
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
    in_ci = os.environ.get("GITHUB_ACTIONS") == "true"
    # Only shared jobs opt in. Four 2 GiB mounts leave half the runner's RAM
    # for PostgreSQL processes, pytest and the OS even at the limit.
    in_memory = in_ci and os.environ.get("CI_POSTGRES_TMPFS") == "1"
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
                *(["--tmpfs", "/var/lib/postgresql/data:rw,size=2g"] if in_memory else []),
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
            reason = "PostgreSQL container could not start: %s" % result.stderr[-300:]
            if in_ci:
                pytest.fail(reason)
            pytest.skip(reason)
        started = True
        deadline = time.monotonic() + 45
        while time.monotonic() < deadline:
            ready = subprocess.run(
                [str(DOCKER), "exec", container, "pg_isready", "-U", "postgres"],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            if ready.returncode == 0:
                break
            time.sleep(0.25)
        else:
            pytest.fail("PostgreSQL container did not become ready")

        dsn = {
            "host": "127.0.0.1",
            "port": port,
            "user": "postgres",
            "password": "postgres",
            "dbname": "postgres",
        }
        connect_deadline = time.monotonic() + 15
        while True:
            try:
                connection = psycopg2.connect(**dsn)
                break
            except psycopg2.OperationalError:
                if time.monotonic() >= connect_deadline:
                    raise
                time.sleep(0.25)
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
        connection.close()
        yield psycopg2, dsn
    finally:
        if started:
            _remove_container(container)
