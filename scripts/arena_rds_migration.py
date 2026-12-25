#!/usr/bin/env python3
"""Apply exact merged Arena SQL through the dedicated, bounded RDS login."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import stat
from pathlib import Path
import re
import subprocess
import sys

import psycopg2

try:
    from scripts.gateway_iam_session import ADMIN_PROFILE, DEFAULT_PROFILE, AWS_CLIENT_CONFIG, gateway_iam_session
except ModuleNotFoundError:
    from gateway_iam_session import ADMIN_PROFILE, DEFAULT_PROFILE, AWS_CLIENT_CONFIG, gateway_iam_session

ACCOUNT = "493765492819"
REGION = "us-east-1"
REMOTE = "https://github.com/leadpoet/leadpoet.git"
INSTANCE = "leadpoet-subnet-arena"
HOST = "leadpoet-subnet-arena.cgfmio6maf8s.us-east-1.rds.amazonaws.com"
USER = "arena_migrator"
CONTACT_PILOT = "1046-independent-contact-pilot.sql"
EMAIL_REVISION = "1129-register-email-revision-opening.sql"
EMAIL_REVISION_REVIEW = "6fb75cfa6679e8e44d43ddf874a004040cce42bc0d9c764fa39923a2acc13e14"
PARTNER_BINDING = "1133-register-partner-binding-opening.sql"
PARTNER_BINDING_REVIEW = "d14fc95f72b174aef096091634780ed49212658b5709b341d2f8f28964a09d98"
PRECEDENCE_PAIR = "1135-register-precedence-pair-opening.sql"
PRECEDENCE_PAIR_REVIEW = "595676e2b928eb64f7e250c15b2da75d9e3748394b03d359878b8be661e33a05"
AUDIENCE_SCOPE = "1137-register-audience-scope-opening.sql"
AUDIENCE_SCOPE_REVIEW = "2d000f7ef3a9989f8200123166282c086cc2f6dfb1322cfe7cbaf5819dd26328"
WORDING = "1123-register-factory-wording.sql"
SALES_SOURCE = "1128-register-sales-source-opening.sql"
SALES_SOURCE_REVIEW = "d54ec22249b7c720849b44d2a40cff67af7eef297f561239c4e99d9fe7ef7afb"
WITHHELD = "1130-register-withheld-opening.sql"
WITHHELD_REVIEW = "a6c2f46fa3df26b0a7870243f43d603662a99cc5c4678cdb045e3d7eb71b1c80"
SALES_POLICY = "1127-register-sales-policy-opening.sql"
SALES_POLICY_REVIEW = "2c17dad592bdd743d0222224c15f80769432c76fa38dddf4508ef8fb80f67417"
ADVOCACY = "1126-register-advocacy-opening.sql"
ADVOCACY_REVIEW = "556a55fa0b05f0073bec0fb178f401cd62562339df5ba72f7cbcae1cffe104de"
WORDING_REVIEW = "1eb64db74fd1ec7512ed0e79f17f9ba48adf7c9cb41534038f06270f4aaa6c2a"
SECRET = "leadpoet/arena/migrations/pranav"
ROLE_QUERY = """
SELECT jsonb_build_object(
 'database',current_database(),'user',current_user,'session_user',session_user,
 'ssl',(SELECT ssl FROM pg_stat_ssl WHERE pid=pg_backend_pid()),
 'version',current_setting('server_version_num')::int,'recovery',pg_is_in_recovery(),
 'transaction_read_only',current_setting('transaction_read_only')::boolean,
 'flags',jsonb_build_array(r.rolcanlogin,r.rolsuper,r.rolcreatedb,r.rolcreaterole,
                         r.rolreplication,r.rolbypassrls,r.rolinherit),
 'memberships',(SELECT coalesce(jsonb_agg(jsonb_build_array(g.rolname,
      m.admin_option,m.inherit_option,m.set_option) ORDER BY g.rolname),'[]'::jsonb)
   FROM pg_auth_members m JOIN pg_roles g ON g.oid=m.roleid WHERE m.member=r.oid),
 'schema_ready',has_schema_privilege(current_user,'public','USAGE') AND
                has_schema_privilege(current_user,'public','CREATE WITH GRANT OPTION'),
 'temporary_ready',has_database_privilege(current_user,current_database(),'TEMPORARY'),
 'external_definers',EXISTS(
   SELECT 1 FROM pg_proc p JOIN pg_namespace n ON n.oid=p.pronamespace
   WHERE p.prosecdef AND n.nspname NOT IN ('pg_catalog','information_schema')
     AND p.proowner NOT IN (r.oid,'lab_arena_owner'::regrole)
     AND has_schema_privilege(current_user,n.oid,'USAGE')
     AND has_function_privilege(current_user,p.oid,'EXECUTE')),
 'container_owner',EXISTS(SELECT 1 FROM pg_database WHERE datdba=r.oid) OR
                   EXISTS(SELECT 1 FROM pg_namespace WHERE nspowner=r.oid))
FROM pg_roles r WHERE r.rolname=current_user
"""


class MigrationError(RuntimeError):
    """Safe messages only; never include provider or database exception text."""


def require(condition, message):
    if not condition:
        raise MigrationError(message)


def git(repo, *args):
    try:
        return subprocess.run(["git", "-C", str(repo), *args], check=True,
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                              timeout=60).stdout
    except (OSError, subprocess.SubprocessError):
        raise MigrationError("repository verification failed") from None


def verified_sql(repo, migration, commit, expected_hash):
    repo, migration = Path(repo).resolve(), Path(migration).resolve()
    require(migration.parent == repo / "scripts" and
            re.fullmatch(r"[0-9]{2,4}-[a-z0-9][a-z0-9-]*\.sql", migration.name),
            "migration must be a numbered repo/scripts SQL file")
    require(re.fullmatch(r"[0-9a-f]{40}", commit or "") and
            re.fullmatch(r"[0-9a-f]{64}", expected_hash or ""), "invalid commit or hash")
    git(repo, "fetch", "--no-tags", REMOTE, "refs/heads/main")
    main = git(repo, "rev-parse", "FETCH_HEAD").decode().strip()
    git(repo, "merge-base", "--is-ancestor", commit, main)
    git(repo, "merge-base", "--is-ancestor", main, "HEAD")
    require(not git(repo, "status", "--porcelain", "--untracked-files=all"),
            "repository must be clean and include current main")
    relative = "scripts/" + migration.name
    sql = git(repo, "show", f"{commit}:{relative}")
    require(migration.read_bytes() == sql and hashlib.sha256(sql).hexdigest() == expected_hash,
            "migration bytes or hash differ")
    return sql


def connect(local_port, ca_file, *, profile=DEFAULT_PROFILE):
    require(profile in (DEFAULT_PROFILE, ADMIN_PROFILE), "unapproved AWS profile")
    require(isinstance(local_port, int) and 1 <= local_port <= 65535,
            "invalid local tunnel port")
    ca_file = Path(ca_file).expanduser().resolve()
    require(ca_file.is_file(), "CA file is unavailable")
    session = gateway_iam_session(profile=profile)
    db = session.client("rds", config=AWS_CLIENT_CONFIG).describe_db_instances(
        DBInstanceIdentifier=INSTANCE)["DBInstances"]
    require(len(db) == 1 and db[0].get("DBInstanceArn") ==
            f"arn:aws:rds:{REGION}:{ACCOUNT}:db:{INSTANCE}" and
            db[0].get("Endpoint", {}).get("Address") == HOST and
            db[0].get("Endpoint", {}).get("Port") == 5432 and
            db[0].get("DBName") == "postgres" and db[0].get("Engine") == "postgres", "RDS target identity differs")
    instance = db[0]
    status = instance.get("DBInstanceStatus")
    optimizing = status == "storage-optimization" and instance.get("StorageType") == "gp3"
    require(status == "available" or (optimizing and instance.get("PendingModifiedValues") == {}
            and not instance.get("ReadReplicaSourceDBInstanceIdentifier")), "RDS writer is not ready for migration")
    value = session.client("secretsmanager", config=AWS_CLIENT_CONFIG).get_secret_value(SecretId=SECRET)
    require(value.get("Name") == SECRET and re.fullmatch(
        rf"arn:aws:secretsmanager:{REGION}:{ACCOUNT}:secret:{re.escape(SECRET)}-[A-Za-z0-9]{{6}}",
        value.get("ARN", "")), "migration secret identity differs")
    secret = json.loads(value["SecretString"])
    require(isinstance(secret, dict) and set(secret) == {"username", "password", "host", "port", "dbname"}
            and secret.get("username") == USER and secret.get("host") == HOST
            and type(secret.get("port")) is int and secret["port"] == 5432
            and secret.get("dbname") == "postgres" and isinstance(secret.get("password"), str)
            and bool(secret["password"]), "migration secret contract differs")
    connection = psycopg2.connect(host=HOST, hostaddr="127.0.0.1", port=local_port,
        dbname="postgres", user=USER, password=secret["password"], sslmode="verify-full",
        sslrootcert=str(ca_file), connect_timeout=15, application_name="arena_reviewed_migration")
    try:
        connection.autocommit = True
        with connection.cursor() as cursor:
            cursor.execute(ROLE_QUERY)
            state = cursor.fetchone()[0]
        require(state.get("database") == "postgres" and state.get("user") == USER
                and state.get("session_user") == USER and state.get("ssl") is True
                and 170000 <= state.get("version", 0) < 180000 and state.get("recovery") is False
                and state.get("flags") == [True, False, False, False, False, False, False]
                and state.get("memberships") == [["lab_arena_owner", False, True, True]]
                and state.get("schema_ready") is True and state.get("temporary_ready") is True
                and (not optimizing or state.get("transaction_read_only") is False)
                and state.get("container_owner") is False
                and state.get("external_definers") is False, "database authority differs")
        return connection
    except BaseException:
        connection.close()
        raise


def _wording_review(path, expected):
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(fd, "rb") as stream:
            info = os.fstat(stream.fileno())
            require(stat.S_ISREG(info.st_mode) and info.st_uid == os.getuid() and not info.st_mode & 0o077,
                    "need a private owner-only review file")
            raw = stream.read(16385)
        require(len(raw) <= 16384 and hashlib.sha256(raw).hexdigest() == expected,
                "unexpected wording review")
        return (raw,)
    except OSError:
        raise MigrationError("wording review unavailable") from None


def _stage_receipts(cursor, windows, wording=False):
    # Only verified receipt bytes enter this connection. COPY keeps them out of SQL text.
    table = "wording_review" if wording else "ci1_receipts"
    cursor.execute(f"CREATE TEMP TABLE {table} (ordinal integer PRIMARY KEY, wire_hex text NOT NULL)")
    data = io.StringIO("".join(f"{i}\t{raw.hex()}\n" for i, raw in enumerate(windows, 1)))
    cursor.copy_expert(f"COPY pg_temp.{table} FROM STDIN", data)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check-access", action="store_true")
    mode.add_argument("--verify-only", type=Path)
    mode.add_argument("--apply", type=Path)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--commit")
    parser.add_argument("--expected-sha256")
    parser.add_argument("--contact-pilot-dir", type=Path,
                        help="Original private candidate for the disabled independent contact registration only")
    parser.add_argument("--email-revision-review", type=Path, help="Exact private scope summary for 750 only")
    parser.add_argument("--partner-binding-review", type=Path, help="Exact private partner binding summary only")
    parser.add_argument("--precedence-pair-review", type=Path, help="Exact private precedence pair summary only")
    parser.add_argument("--audience-scope-review", type=Path, help="Exact private audience scope summary only")
    parser.add_argument("--wording-review", type=Path, help="Verified private scope summary for 633 only")
    parser.add_argument("--sales-source-review", type=Path, help="Verified private source registration for 746 only")
    parser.add_argument("--withheld-review", type=Path, help="Verified private ten-slot scope for card 135 only")
    parser.add_argument("--sales-policy-review", type=Path, help="Verified private scope summary for 700 only")
    parser.add_argument("--advocacy-review", type=Path, help="Verified private scope summary for 670 only")
    parser.add_argument("--local-port", type=int)
    parser.add_argument("--ca-file", type=Path)
    parser.add_argument("--aws-profile", choices=(DEFAULT_PROFILE, ADMIN_PROFILE), default=DEFAULT_PROFILE)
    args = parser.parse_args(argv)
    try:
        migration = args.verify_only or args.apply
        contact = migration is not None and migration.resolve().name == CONTACT_PILOT
        require(not args.contact_pilot_dir or contact, "contact receipts require the contact registration")
        require(not (args.apply and contact) or args.contact_pilot_dir, "contact registration requires receipts")
        reviews = {
            EMAIL_REVISION: (args.email_revision_review, EMAIL_REVISION_REVIEW),
            PARTNER_BINDING: (args.partner_binding_review, PARTNER_BINDING_REVIEW),
            PRECEDENCE_PAIR: (args.precedence_pair_review, PRECEDENCE_PAIR_REVIEW),
            AUDIENCE_SCOPE: (args.audience_scope_review, AUDIENCE_SCOPE_REVIEW),
            WORDING: (args.wording_review, WORDING_REVIEW),
            ADVOCACY: (args.advocacy_review, ADVOCACY_REVIEW),
            SALES_POLICY: (args.sales_policy_review, SALES_POLICY_REVIEW),
            SALES_SOURCE: (args.sales_source_review, SALES_SOURCE_REVIEW),
            WITHHELD: (args.withheld_review, WITHHELD_REVIEW),
        }
        selected = migration.resolve().name if migration else None
        for name, (path, _) in reviews.items():
            require(not path or selected == name, "private summary requires its own registration")
        review = selected in reviews
        path, digest = reviews.get(selected, (None, None))
        require(not (args.apply and review) or path, "registration requires private summary")
        windows = None
        if args.check_access:
            require(not args.commit and not args.expected_sha256, "check-access accepts no migration binding")
            sql = None
        else:
            sql = verified_sql(args.repo, migration, args.commit, args.expected_sha256)
        if path:
            windows = _wording_review(path, digest)
        if args.contact_pilot_dir:
            from scripts.collection_contact_pilot import registration_receipts
            try:
                windows = registration_receipts(args.contact_pilot_dir)
            except Exception:
                raise MigrationError("contact candidate verification failed") from None
        if not args.verify_only:
            require(args.local_port is not None and args.ca_file is not None,
                    "local-port and ca-file are required")
            connection = connect(args.local_port, args.ca_file, profile=args.aws_profile)
            try:
                if args.apply:
                    with connection.cursor() as cursor:
                        if windows is not None:
                            _stage_receipts(cursor, windows, review)
                        cursor.execute(sql.decode("utf-8"))
            finally:
                connection.close()
        if (contact or review) and args.verify_only and windows is None:
            print("ARENA_MIGRATION_SQL_ONLY")
        else:
            print("ARENA_MIGRATION_APPLIED" if args.apply else "ARENA_MIGRATION_READY")
        return 0
    except MigrationError as exc:
        print(f"ARENA_MIGRATION_ERROR: {exc}", file=sys.stderr)
    except Exception as exc:
        message = ("migration requires a separately reviewed privileged channel"
                   if getattr(exc, "pgcode", None) == "42501" else "migration operation failed")
        print(f"ARENA_MIGRATION_ERROR: {message}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
