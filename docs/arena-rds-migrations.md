# Routine Arena RDS migrations

## Who can register an experiment

Gavin and Pranav can each create an SN71 experiment and register its approved
scope using their own authorized `leadpoet-lab` session. Start with the
[Poet experiment card](https://github.com/leadpoet/Poet-26B/blob/main/docs/experiment-method-2026-12-10.md#what-needs-a-card)
and reference it in the registration PR. The `pranav` suffix on the migration
secret is a historical name. Check your access before handing off work.

From the reviewed checkout, use the port of your authorized local tunnel
and the verified regional RDS CA file.

```sh
aws sts get-caller-identity --profile leadpoet-lab --region us-east-1 --query Arn --output text
python3.11 -B -m scripts.arena_rds_migration --check-access --local-port "$PORT" --ca-file "$CA"
```

Confirm your own LabOperator identity in the [production account](production-access.md).
With `--check-access`, `ARENA_MIGRATION_READY` confirms a live TLS connection
and the bounded `arena_migrator` role. An STS identity, queue preview or
`--verify-only` result alone cannot establish migration access. A denial of
`DescribeSecret` alone does not establish that the helper will fail. Never
print the secret. If the live check fails, stop and resolve the exact failure
without switching identities or changing access.

Reconcile prior registration, selection and issuance before you
[verify and apply](#verify-and-apply) the reviewed migration. Preserve any
private review requirements. [Queue selection](collection-queue-access.md)
is separate. Each call still needs a funded SN71 claim.

## Connection and authority

Use `scripts/arena_rds_migration.py` for reviewed, merged migrations with the
normal `leadpoet-lab` profile. It does not read the RDS master secret and has no
master-login fallback. It requires an existing localhost tunnel to the fixed
Arena RDS endpoint and the verified regional RDS CA file. Tunnel setup is a
separate authorized operation. The helper does not start or stop shared tunnels.
An operator explicitly authorized to use Admin may pass `--aws-profile leadpoet-admin`.
This uses the existing verified, non-refreshable Admin cache to read the same migration
secret. Database, TLS, role and protected-commit checks are identical.

Routine Arena migrations use this channel. Changes to shared platform owners or
AWS IAM remain separate privileged operations; this does not grant AWS Admin.

## One-time access setup

A separately authorized administrator creates `arena_migrator` with a generated
password stored only in Secrets Manager. Do not put passwords in SQL files,
command arguments, logs or Git. First apply the reviewed
[`692-arena-migration-definer-boundary.sql`](../scripts/692-arena-migration-definer-boundary.sql)
and verify that `lab_arena_owner` cannot execute a non-system security
definer owned by another role. The November 13 audit found 17 legacy functions
executable by PUBLIC, all owned by `postgres`. Granting schema CREATE before
closing that access would not establish the intended authority boundary. Keep
existing explicit `anon`, `authenticated`, and `service_role` grants unchanged.
The helper refuses access if this boundary later changes. These are the required
non-secret grants after that check passes:

```sql
CREATE ROLE arena_migrator LOGIN NOINHERIT NOSUPERUSER NOCREATEDB
  NOCREATEROLE NOREPLICATION NOBYPASSRLS;
GRANT lab_arena_owner TO arena_migrator
  WITH ADMIN FALSE, INHERIT TRUE, SET TRUE;
GRANT CONNECT, TEMPORARY ON DATABASE postgres TO arena_migrator;
GRANT USAGE ON SCHEMA public TO arena_migrator;
GRANT CREATE ON SCHEMA public TO arena_migrator WITH GRANT OPTION;
```

Set the generated password through a private parameterized setup operation.
Do not grant `postgres`, `arena_admin`, `rds_superuser`, replication, platform
owner roles or role-membership administration. Do not change application owners,
request roles, the authenticator, current table ACLs or RLS.

The dedicated secret name is `leadpoet/arena/migrations/pranav`. Its JSON has
exactly `username`, `password`, `host`, `port`, `dbname`: username
`arena_migrator`, fixed RDS hostname
`leadpoet-subnet-arena.cgfmio6maf8s.us-east-1.rds.amazonaws.com`, numeric port
`5432`, database `postgres`, and the generated password. Restrict secret reads
to the exact returned ARN and verified, authorized operator principals.
Preserve scoped RDS metadata reads and existing authorized transport access.
After this channel passes live verification, remove its routine master-secret
read permission. Do not remove that permission before the replacement works.
Password authentication avoids an RDS configuration change to enable IAM DB
authentication. A dedicated IAM login can be evaluated separately if needed.

## Verify and apply

Helper behaviour and its commands are owned by `scripts/arena_rds_migration.py`
(`--help`) and `tests/test_arena_rds_migration.py`.

Before apply, test the exact SQL in disposable PostgreSQL, verify the live schema
gap, and complete the normal review and release checks. After apply, verify the
live schema and affected behavior. A success response alone does not prove the
migration's postconditions. The helper sends unchanged SQL on one connection
with driver autocommit enabled. Explicit `BEGIN`/`COMMIT` remains authoritative;
standalone `CREATE INDEX CONCURRENTLY` is not wrapped in an extra transaction.
An error can leave partial effects for nontransactional SQL. Inspect its live
state before retrying. Do not split or rewrite reviewed SQL during apply.
Drain callers before replacing a function that guards paid work: table locks
taken by the migration do not fence an old function body that is still running.

### Independent contact pilot

For [Poet card 2](https://github.com/leadpoet/Poet-26B/blob/main/results/cards/contact-independent-v1-2026-12-18.md),
keep the original candidate with its custodian. Use the merged checkout and
the independently checked commit and migration digest. The existing authorized
operator can verify the original files in place without connecting to RDS.

```sh
python -B -m scripts.arena_rds_migration \
  --verify-only scripts/1046-independent-contact-pilot.sql \
  --commit "$COMMIT" --expected-sha256 "$SQL_SHA256" \
  --contact-pilot-dir "$PRIVATE_CANDIDATE"
```

Without the directory, verification prints `ARENA_MIGRATION_SQL_ONLY`.
With the directory, `ARENA_MIGRATION_READY` also confirms the receipt check.
Neither verification checks live database access or funding. Applying 1046 requires
the directory and an operator already authorized for both the private input
and its destination. Verify worker staging rights and the absence of prior
work first. The helper checks the pinned registry and all eight receipts
before database access. It streams only those receipts into a temporary table.
The unchanged SQL checks their combined digest again and stores four evaluation
rosters and batches with eight disabled scopes. The database stores the 20 pilot
scenario IDs. No tasks or keys belong in this operation.

Verify the four exact batches, eight disabled hashes and absence of selection,
jobs and priority writes in custody. Return only counts, digests and status.
This does not install worker inputs, enable a stage or authorize a claim.

## Authority and exclusions

This is full ownership authority over `lab_arena_owner` objects and their data.
It includes function, ACL, trigger and RLS changes. The schema CREATE grant also
permits creating public-schema objects and delegating CREATE. Existing migrations
need its grant option to temporarily grant/revoke CREATE for `lab_arena_owner`.
Run SQL as the migration login with inherited owner rights; `SET ROLE
lab_arena_owner` would lose the login's schema grant option. New persistent
objects must end owned by the reviewed application owner. Check owners and ACLs
afterward. The migration login must remain unable to execute other owners'
non-system security definers. This catalog check supplements privilege review;
it does not make arbitrary application-owner SQL safe.

The Git/path/hash gates prevent routine mistakes. They are not a security barrier
against a person who controls the login or helper. This design does not claim to
permit arbitrary DDL while preventing data access, or enforce reviewed SQL only.

Changes to other owners' objects, schemas, database settings, extensions, roles,
memberships or authentication require a separately reviewed privileged operation.
Do not add owner memberships when a migration fails. In the inspected migration
range 575–688, examples that need this separate authority include:

- `593-lab-arena-capture-summary-reader.sql`: creates/alters a role and can grant
  its membership. Re-running it still performs `ALTER ROLE`.
- `667-lab-arena-atomic-icp-bank-publication.sql`: changes the shared qualification
  table/index and publication function. Do not grant the broad `postgres` owner
  role to make it work.


PostgreSQL privileges enforce this boundary for every migration; there is no
migration-number allowlist or denylist. A transaction already committed by a
script is not rolled back by a later failure or connection close. Historical
migrations outside that range have not been classified. Use the existing
separately authorized channel for an exception.
