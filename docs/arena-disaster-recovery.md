# Arena disaster recovery

This runbook covers recovery verification on **new, isolated targets**. It does
not authorize a production restore, endpoint switch, service restart, wallet
activation or chain write. The database named `leadpoet-subnet-arena` is
production (AWS RDS, account `493765492819`, `us-east-1`). Decommission of
Supabase project `qplwoislplkcegvdmbim` was authorized on October 29, 2026 only
after its necessary historical data is preserved in AWS; confirm its deletion and
stopped billing before treating it as gone. Leave other Supabase projects untouched.
Keep the pre-migration backup snapshot `snap-0ab1ae007cff3f842` (external backup
receipt SHA-256
`4b70cf70c07a26ce52444f239a710cc23449b4ec46aa56cbfc1bceea7cf9f681`) and the
rollback evidence; deleting either needs owner approval. Do not delete Supabase
source data, the verified backup or rollback evidence.
The backup plans are owned by [the deployed template](../deploy/aws/arena-recovery-backups.yml)
and `tests/test_arena_recovery_backups.py`.

## Before a recovery test

### Routine operator protection

The deployed `deploy/aws/arena-routine-operator-corpus-deny.json` is an additive
deny overlay for the existing LabOperator Identity Center inline policy. It
blocks object/version deletion and bucket retention/versioning changes on the
two exact corpus buckets. It grants no permissions and preserves capture writes,
version reads, retention extensions and isolated test-bucket cleanup.

For later updates, preserve other inline statements and provision the permission
set; do not edit only its generated SSO role. Repeat the relevant live checks.
Admin maintenance stays separate. This does not replace Object Lock or protect
the currently unlocked private-model bucket from a compromised administrator.

### Isolated test gates

1. Verify the AWS principal, account and region through the canonical access
   workflow. Inventory existing plans, vaults and recovery points before applying
   the template. Use exact resource identifiers; do not select broad tags. After
   replacing a host volume, update the exact backup selection and role scope,
   then prove a completed backup of the new volume.
2. Choose the intended recovery time and record the exact RDS recovery point or
   PITR timestamp, available restore window, source identity and encryption key.
   Record each required S3 key, version ID, checksum and retention date. Keep
   manifests and application data private. A current object listing alone cannot
   identify the versions required by an older database.
3. Record read-only production state: active endpoints, publication identifiers
   and hashes, current accepted/signed weight state, and relevant execution and
   accounting state. Use these records to check that the test changes none of
   them. Do not invoke provider calls or chain submission to collect evidence.
4. Select distinct target names and a private network boundary. The restored
   database must have no ingress from gateway, validator or dashboard clients.
   Give only the verification runner access. Provide no route from restored
   workloads to production services, providers or chain endpoints.
5. Review the exact restore request and target configuration. Do not use commands
   that contain the production database as a destination. Check restored database
   scheduling, subscriptions and other automatic work before allowing access;
   do not enable copied jobs. Do not start restored host images or attach their
   disks to production hosts. Mount inspection copies read-only where practical.

## Restore and verify on isolated targets

1. Restore RDS to a **new** identifier and endpoint. Restore selected corpus
   versions into a distinct private target. Preserve the production database,
   buckets and object versions. The verifier must use the new target identities
   and hostname-verified TLS; fail if any destination is a production endpoint.
2. Compare the restored database with a reference captured for that recovery
   point. Check schema and table inventories, owners, grants/RLS, functions,
   constraints, indexes, sequences and required extensions. Compare table row
   counts and deterministic full-row hashes where a matching reference exists.
   For sampled checks, record the exact scope and hashes. Later moving production
   counts are not an exact reference for an older restore.
3. Resolve restored database references to the matching source, input, output,
   score, request, response and journal artifacts. Read exact S3 version IDs and
   verify expected hashes. Include the configured application prefix and
   `private/arena-training/`; do not treat only the training folder as the corpus.
   Reject missing or ambiguous versions. A hash proves matching bytes, not a
   complete set of required artifacts.
4. Verify execution-journal identity, lease generation, claim hashes and ordered
   segment hashes through the existing readers. A recovered journal prefix is
   incomplete; do not promote it to a final trajectory. The unsent tail of a
   crashed worker cannot be recovered from S3. For host-state inspection, include
   the validator's configured state directory (normally
   `/var/lib/leadpoet/arena-validator`) and its signed/outcome journals. Preserve
   wallet files, but do not activate wallets, signing services, validators or
   other production daemons on a recovery target.
5. Repeat the read-only production checks. Confirm endpoint configuration,
   publications, accepted/signed weight history and recorded execution/accounting
   state were not changed by the test. Distinguish normal concurrent progress
   from test actions; investigate any unexplained difference. Do not publish a
   restored round or broadcast weights as a test.
6. Save a private receipt with source and target identities, recovery-point age,
   duration, checksums, passes, failures and exclusions. Remove only the exact
   disposable targets under the approved cleanup scope. Verify cleanup. Preserve
   production resources, source recovery points and their keys.

## PostgreSQL restore traps

- `pg_stat_ssl` measures only the pooler-to-backend hop.
- Never use `--clean`: dropping or recreating `public` loses its default PUBLIC
  USAGE grant.
- Extension-member ACLs are archived separately from `CREATE EXTENSION`.
- A restore closes gaps in dropped-column `attnum`; compare visible column
  ordinals, not raw `attnum`.
- Never use `--no-acl`, `DROP OWNED` or `CASCADE` to make a restore pass.

## Limits and completion criteria

Current protection and the deployed template are in the same account and region.
They do not prove recovery after loss of that account, region or its access.
Encrypted RDS and EBS snapshots depend on their source KMS keys and usable key
permissions. A vault does not remove that dependency. The live validator and
dashboard volumes are unencrypted; their ordinary EBS snapshots remain
unencrypted. Do not claim that vault encryption changes this. EBS snapshots are
crash-consistent; they do not prove application-consistent recovery.

The deployed vault has COMPLIANCE lock configured with minimum seven-day and
maximum 90-day retention. Check `LockDate` in AWS before assuming the lock is
irreversible. Its planned finite 14/35-day expiration is not
permission to delete production data, existing snapshots or corpus objects.

A recovery test is complete only when the selected recovery point restores,
the declared database/artifact checks pass, production remains unaffected and
cleanup is verified. Record failures and missing references explicitly. The S3
proof does not establish RDS or host restore success by itself. Use each
separate receipt. These bounded tests do not prove complete corpus coverage or
an end-to-end application failover. The PITR target became query-ready in about
18 minutes; that is one rehearsal measurement, not a recovery-time guarantee.

RDS is Single-AZ. Snapshot creation can briefly suspend I/O, even though no
service is stopped. Keep the supplemental window separate from the native
09:00–09:30 UTC window and inspect query latency and round progress after changes.
A Multi-AZ conversion is a separate availability/cost decision.
