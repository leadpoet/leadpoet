# Queue priority through existing AWS sign-in

Gavin and Pranav use their usual AWS Identity Center users and the existing
`LabOperator` role. A shared machine credential connects the command to
PostgreSQL. Neither person creates an account or enters a database password.
The existing migration credential remains dedicated to its current operator.

## Use

From the subnet checkout, with the normal local RDS tunnel, regional CA and the
original private receipt, run:

```sh
python -m scripts.queue_priority --receipt "$RECEIPT" --local-port "$PORT" --ca-file "$CA"
python -m scripts.queue_priority --receipt "$RECEIPT" --local-port "$PORT" --ca-file "$CA" --apply
```

The first command previews the counts. The second rechecks the live queue under
the claim lock. Only exact, registered, unissued slots from a database-owner
approved receipt can be selected or moved to first priority. Previously issued
jobs, transferred slots, provider holds and the original spend limits retain
their existing treatment. An unregistered slot stays pending. Eligible slots
in the same receipt can move now, and rerunning the receipt picks up later
registrations. Only a committed change writes an audit row.
Check new job starts and accepted results for the
same slots after applying. A rank change alone does not prove execution.

The initial receipt covers P7–P10, ordinals 400–403, 1,792 draws and
116,480,000 microusd of original provider caps. Its exact file SHA-256 is
`ff28f79c97df07ed2d8408df5a25bd891afd9144f3ba534f0d94e4ed16a0dde6`.
The private scope file is in the collection gateway's `research-receipts`
directory. Future windows require the owner to approve their exact digest,
row count, purpose and combined original cap before the command can use them.

## One-time deployment

Use the existing [reviewed privileged-operation and RDS migration process](arena-rds-migrations.md).
The facility is live only after all of the following steps succeed.

1. Under the separately authorized database provisioning identity, create the
   group, private schema and a locked machine role in one transaction. On a
   retry, inspect existing objects and their privileges before resuming.

   ```sql
   BEGIN;
   CREATE ROLE arena_queue_priority NOLOGIN INHERIT NOSUPERUSER NOCREATEDB
     NOCREATEROLE NOREPLICATION NOBYPASSRLS;
   CREATE ROLE arena_queue_executor NOLOGIN NOINHERIT NOSUPERUSER NOCREATEDB
     NOCREATEROLE NOREPLICATION NOBYPASSRLS;
   GRANT arena_queue_priority TO arena_queue_executor
     WITH ADMIN FALSE, INHERIT TRUE, SET FALSE;
   CREATE SCHEMA arena_ops AUTHORIZATION lab_arena_owner;
   REVOKE ALL ON SCHEMA arena_ops FROM PUBLIC;
   GRANT CONNECT ON DATABASE postgres TO arena_queue_executor;
   COMMIT;
   ```

2. Apply the [reviewed queue migration](../scripts/844-scoped-queue-priority-operator.sql)
   through the existing database owner. From the machine role, verify it
   can use the private schema and execute the priority function, has no
   membership in `lab_arena_owner`, and cannot write the scope allowlist,
   queue selection, grants or audit records directly. Review all reachable
   non-system security-definer functions and application table writes before
   enabling login. The only queue-writing capability for this role should be
   the new function.

3. Validate and deploy the [Secrets Manager template](../deploy/aws/arena-queue-priority-access.yml)
   in `us-east-1`, account `493765492819`. Compare the LabOperator ARN and
   immutable role ID with the live SSO role first. The generated secret belongs
   only to the queue machine role. The resource policy grants its read to
   the `gavin` and `pranav` sessions of the existing LabOperator role. The
   template creates no human accounts or account-wide permission grants.

4. Bind the machine credential once in the approved DBA provisioning process.
   The provisioning principal needs an existing Secrets Manager read grant
   for this new secret. The policy's explicit deny applies to other
   LabOperator sessions. Use the provisioning process's authenticated AWS SDK
   client and existing, verified-TLS DBA connection to the Arena writer.
   From the reviewed repository root, run the following operation inside that
   process. The [access check](../scripts/check_queue_executor_access.sql)
   verifies the locked machine role, its exact membership, the approved
   routine and effective privileges on non-system objects. If it fails,
   investigate the grants while the role remains locked. Keep the secret and
   verifier out of command arguments,
   SQL tracing, exception output, files and Git.

   ```python
   from pathlib import Path
   from psycopg2.extensions import encrypt_password

   machine = secrets_client.get_secret_value(
       SecretId="leadpoet/arena/queue-priority", VersionStage="AWSCURRENT",
   )
   verifier = encrypt_password(
       machine["SecretString"], "arena_queue_executor", dba_conn, "scram-sha-256",
   )
   with dba_conn, dba_conn.cursor() as cursor:
       cursor.execute("SELECT rolcanlogin FROM pg_catalog.pg_roles WHERE rolname='arena_queue_executor'")
       if cursor.fetchone() != (False,):
           raise RuntimeError("Expected the locked queue machine role")
       cursor.execute(Path("scripts/check_queue_executor_access.sql").read_text(encoding="utf-8"))
       cursor.execute("ALTER ROLE arena_queue_executor LOGIN PASSWORD %s", (verifier,))
   ```

   Each operator's local `leadpoet-lab` profile can point to their usual AWS
   SSO session and the account's LabOperator role.

5. Rerun the access check immediately after committing and after future
   grant changes. Disable the machine login if the check fails. Preview
   the original receipt from the two intended SSO identities, then
   apply the approved request once and verify live dispatch. Compare the
   database's scope digest with the private file. CloudTrail identifies the
   SSO session reading the secret. Database writes use the shared machine
   identity.

To withdraw one operator, remove that session from the reviewed resource
policy, rotate the machine credential and close outstanding sessions as
appropriate. To pause access for both, disable the database machine login and
end its existing sessions. Ordinary collection and Pranav's migration path
operate independently of this facility.
