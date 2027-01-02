"""Shared disposable PostgreSQL fixture for migration contract tests."""
from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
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
STARTUP_SECONDS = 45
CONNECTION_GRACE_SECONDS = 15
CONNECT_TIMEOUT_SECONDS = 2


def wait_until_blocked(observer, waiter, blocker):
    deadline = time.monotonic() + 3
    while time.monotonic() < deadline:
        with observer.cursor() as c:
            c.execute('SELECT %s=ANY(pg_blocking_pids(%s))', (blocker, waiter))
            if c.fetchone()[0]:
                return
        time.sleep(.01)
    pytest.fail('expected transaction lock was not observed')


def run_behind_lock(database, owner, operation):
    """Commit only after this exact competing backend waits on the owner."""
    driver, dsn = database
    with closing(driver.connect(**dsn)) as waiter, waiter:
        waiter_pid = waiter.get_backend_pid()
        with waiter.cursor() as cursor:
            cursor.execute("SET LOCAL statement_timeout = '5s'")
        with ThreadPoolExecutor(max_workers=1) as pool:
            pending = pool.submit(operation, waiter)
            try:
                wait_until_blocked(owner, waiter_pid, owner.get_backend_pid())
                owner.commit()
            except BaseException:
                # The executor joins the waiter on exit. Release the lock first.
                owner.rollback()
                raise
            return pending.result(timeout=5)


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
