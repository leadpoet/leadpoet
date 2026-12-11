# Subnet AWS database HTTP pair

This is packaging for the existing gateway host. It does not provision AWS,
create database roles, change Caddy, switch clients or restart application
services. The migration owner must review and perform those separate steps.

`compose.yaml` pins official PostgREST 14.5 and nginx 1.28.3 images by immutable
multiarchitecture digest. Both run as UID/GID 1000 with no capabilities, a read-only
root and no privilege escalation. Host networking is intentional: the generated
listeners bind only `127.0.0.1:3000` and `127.0.0.1:8081`. The owner must first
verify that those ports are free and that existing TLS routing can reach 8081.
Do not publish 3000 or 8081. This Linux host-network packaging is not a portable
Docker Desktop deployment recipe.

## Private configuration

The renderer takes a mode 0600 JSON regular file with exactly these names,
plus the optional names listed after them:

- `arena_key`: existing Arena `sb_secret_` key; maps to `lab_arena_service` on RDS.
- `gateway_key`: separate existing gateway `sb_secret_` key; maps to `service_role` on RDS.
- `public_key`: existing `sb_publishable_` key for public RPCs; maps to `anon` on RDS.
- `jwt_secret`: dedicated high-entropy signing secret, at least 32 URL-safe
  ASCII characters. Retain the same dedicated AWS secret on ordinary app
  deploys. Do not regenerate it as part of app startup.
- `db_uri`: percent-encoded libpq URI for the dedicated least-privilege
  authenticator. Production must use the exact RDS host/database and
  `sslmode=verify-full&sslrootcert=/run/subnet-api/rds-ca.pem`. The CLI
  requires these TLS settings. Set `SUBNET_API_CA_FILE` to the reviewed AWS
  CA file for compose's read-only mount; neither tool retrieves it.

Optional:

- `capture_reader_key`: the operator website's own distinct `sb_secret_` key; maps
  to `leadpoet_capture_reader`. nginx exposes only its canonical summary POST
  (`lab_arena/RUNBOOK.md`, "Capture summary reader"). The database role can
  retain privileges inherited from existing `PUBLIC` grants; this key's narrow
  HTTP surface does not remove them. Leaving the key out renders the same bytes
  as before it existed.

The API uses only the dedicated AWS RDS PostgREST connection. Do not route
clients or this pair back to Supabase.

Keep existing opaque client keys and the fixed gateway origin. Upgrade or retire
old validators and auditors that still call the hosted source before retiring
that project. A client upgrade must preserve its wallet and weight journals.

Hydrate the retained target input through the existing protected secret
workflow. Keep input and output outside Git. No secret belongs in argv, compose
environment variables, terminal output or Docker logs. The reviewed host
preparation can fetch the pinned target version into memory. For a protected
file-based render, use the pinned private target input:

```sh
python3 scripts/aws_subnet_api.py \
  --secrets-file /run/leadpoet-subnet-api-target-input.json \
  --output-dir /etc/leadpoet-subnet-api/target \
  --owner-uid 1000 --owner-gid 1000 --rest-backend target
```

Create the private parent first. Run only one compose pair at a time. Select
the reviewed target directory through `SUBNET_API_CONFIG_DIR` and the reviewed
RDS CA through `SUBNET_API_CA_FILE`. Place the reviewed RDS CA in that directory
as `db-ca.pem`, owned by UID/GID 1000 with mode 0600. Keep `db_uri` bound to RDS.

The output directory is mode 0700; both configuration files are mode 0600 and
owned by the runtime UID/GID. The renderer emits only a fixed success/error
line. Delete the temporary input after the protected workflow verifies the
output. Never use `nginx -T`, PostgREST dump-config or verbose Docker inspection
to print these files. Container log drivers are disabled; nginx access/error
logs are disabled. Use status, exit codes and bounded authenticated capability
checks for diagnosis. Inspect a failed private configuration only through the
same redacted operator workflow.

The gateway has Docker CLI without a Compose plugin. Do not install a plugin
for this migration. `compose.yaml` remains the reviewed container contract;
local checks compare the native Docker argument lists with every service field.
The owner can start its equivalent pair with the reviewed commands below after
host preparation and RDS identity checks. These commands select the AWS target
configuration. All credential values remain in the private files.

```sh
SUBNET_API_CONFIG_DIR=/etc/leadpoet-subnet-api/target
SUBNET_API_CA_FILE="$SUBNET_API_CONFIG_DIR/db-ca.pem"
docker run --detach --name leadpoet-subnet-api-postgrest-1 \
  --user 1000:1000 --network host --read-only --cap-drop ALL \
  --security-opt no-new-privileges:true --log-driver none \
  --restart unless-stopped --stop-timeout 620 \
  --volume "$SUBNET_API_CONFIG_DIR/postgrest.conf:/run/subnet-api/postgrest.conf:ro" \
  --volume "$SUBNET_API_CA_FILE:/run/subnet-api/rds-ca.pem:ro" \
  postgrest/postgrest:v14.5@sha256:b574528fe109c8343c1247155734d03df8c34b462f342dca0ccc20244fc36ef9 \
  postgrest /run/subnet-api/postgrest.conf
docker run --detach --name leadpoet-subnet-api-nginx-1 \
  --user 1000:1000 --network host --read-only --cap-drop ALL \
  --security-opt no-new-privileges:true --log-driver none \
  --restart unless-stopped --stop-timeout 620 \
  --volume "$SUBNET_API_CONFIG_DIR/nginx.conf:/run/subnet-api/nginx.conf:ro" \
  --tmpfs /tmp:uid=1000,gid=1000,mode=0700 --entrypoint nginx \
  nginx:1.28.3-alpine@sha256:a8b39bd9cf0f83869a2162827a0caf6137ddf759d50a171451b335cecc87d236 \
  -c /run/subnet-api/nginx.conf -g 'daemon off;'
```

Keep the fixed container names. The owner must drain and stop the existing pair
before replacing its private configuration. Prove the running image digests,
host network, UID/GID, read-only mounts and selected private configuration hashes. Complete
cold private HTTP identity/ACL checks before public routing or client changes.
Rendering or a local syntax check does not start either service.

For an allowlist-only nginx change with unchanged keys and signing secret,
the owner may use a graceful nginx reload instead of replacing the pair. Render
from the same private input outside the live directory. Verify that PostgREST
configuration is byte-identical and the nginx difference contains only the
reviewed route. Hold an operator lock, check the live file's expected hash,
preserve its inode and permissions when updating the bound file, then run
`nginx -t` and `nginx -s reload` with the existing `-c` path inside the container.
Keep all command output private because configuration errors may contain keys.
Restore the prior file on validation failure. Verify both allowed and denied
HTTP routes after reload; restore and reload the previous configuration if
verification fails. This does not apply to key or signing-secret rotation.

Starting the pair, routing TLS and changing endpoint/key documents remain
separate owner actions. An explicit API key/signing-secret rotation requires
stopping admission, rendering both private configs and restarting the pair as
one operation. The renderer's two file replacements do not claim atomic live
rotation. Keep the previous verified AWS private pair and release for a reviewed
rollback. A rollback must retain the current RDS authority and durable writes;
do not restore a stale source snapshot or select the retired hosted backend.

## Authentication and HTTP behavior

nginx matches opaque keys with anchored, case-sensitive regular expressions.
Literal nginx map keys are case-insensitive and must not replace these regexes.
Retained PUBLIC-granted RPCs and tables must be unreachable with the capture
reader key, even if SQL `has_function_privilege` or `has_table_privilege`
returns true. PostgREST does not independently validate the issuer string; the
dedicated signer and private nginx-to-PostgREST hop provide that issuer
boundary.

HTTP routing and key handling are owned by `scripts/aws_subnet_api.py` and
`tests/test_aws_subnet_api.py`.

## Read-only database review before service start

The owner must create/review the authenticator on RDS separately. It must be LOGIN,
NOINHERIT, NOSUPERUSER, NOCREATEDB, NOCREATEROLE, NOREPLICATION and NOBYPASSRLS.
On PostgreSQL 17 its only SET memberships must be `anon`, `service_role` and
`lab_arena_service`, plus `leadpoet_capture_reader` once the capture reader is
enabled, with INHERIT and ADMIN false. It must never SET
`lab_arena_owner`, `postgres`, `arena_admin` or a platform owner role.

Run these password-free, read-only review queries on the RDS target:

```sql
SELECT rolname,rolcanlogin,rolinherit,rolsuper,rolcreatedb,rolcreaterole,
       rolreplication,rolbypassrls,rolconfig
FROM pg_roles
WHERE rolname IN ('anon','service_role','lab_arena_service',
                  'leadpoet_capture_reader','lab_arena_owner',
                  'leadpoet_subnet_authenticator');

SELECT granted.rolname AS granted_role,recipient.rolname AS recipient,
       m.admin_option,m.inherit_option,m.set_option
FROM pg_auth_members m
JOIN pg_roles granted ON granted.oid=m.roleid
JOIN pg_roles recipient ON recipient.oid=m.member
WHERE recipient.rolname='leadpoet_subnet_authenticator';

SELECT coalesce(r.rolname,'ALL') AS role,d.datname,s.setconfig
FROM pg_db_role_setting s
LEFT JOIN pg_roles r ON r.oid=s.setrole
LEFT JOIN pg_database d ON d.oid=s.setdatabase
WHERE r.rolname IN ('anon','service_role','lab_arena_service',
                   'leadpoet_capture_reader',
                   'leadpoet_subnet_authenticator') OR s.setrole=0;
```

Replace the example authenticator *name* above with the exact reviewed role
name on RDS. Preserve the restored ACLs/RLS and exact `auth.role()` policy helper.
Review active role/database settings separately from schema restore metadata.
In particular, keep the Arena statement, lock and idle-transaction limits;
`SET ROLE` alone does not apply PostgreSQL login defaults, so prove the actual
PostgREST request behavior. After startup use `lab_arena_whoami` to confirm
current_user/JWT role, session_user and the NOLOGIN/non-BYPASSRLS request role.
Prove all negative ACL cases before production endpoint changes.

For the capture reader, also inventory effective PUBLIC/inherited access. A
NOLOGIN/NOINHERIT role still receives PUBLIC privileges. Do not broaden this
rollout into shared ACL removal or claim SQL-only one-RPC isolation:

```sql
SELECT n.nspname,p.oid::regprocedure,p.prosecdef
FROM pg_proc p JOIN pg_namespace n ON n.oid=p.pronamespace
WHERE n.nspname IN ('public','extensions') AND p.prokind='f'
  AND has_function_privilege('leadpoet_capture_reader',p.oid,'EXECUTE')
ORDER BY 1,2;

SELECT n.nspname,c.relname
FROM pg_class c JOIN pg_namespace n ON n.oid=c.relnamespace
WHERE n.nspname IN ('public','extensions') AND c.relkind IN ('r','p','v','m','f')
  AND (has_table_privilege('leadpoet_capture_reader',c.oid,
         'SELECT,INSERT,UPDATE,DELETE,TRUNCATE,REFERENCES,TRIGGER')
       OR has_any_column_privilege('leadpoet_capture_reader',c.oid,
         'SELECT,INSERT,UPDATE,REFERENCES'))
ORDER BY 1,2;
```

Before enabling that key, verify the exact summary signature/definition/ACL,
reviewed role memberships and absence of unexpected summary overloads. Prove
the reader-only nginx restriction with the pinned real pair, then verify actual
loopback binds and private JWT/config handling. Direct SQL or an exposed backend
would bypass this HTTP boundary. Keep the key disabled if these checks fail.

## Local verification

Local tests do not prove RDS TLS, retained data/ACL parity, public TLS routing,
deployed releases or real production workflow completion. Those remain owner
verification gates.
