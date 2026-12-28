# Queue priority through existing AWS sign-in

Gavin (`gavin` or `gavin-admin`) and Pranav (`pranav`) use the existing
`LabOperator` role. A shared machine credential connects the command to
PostgreSQL. Neither person creates an account or enters a database password.
Gavin and Pranav can also register approved experiments with verified
[Arena migration access](arena-rds-migrations.md#who-can-register-an-experiment).
Check that access separately. Queue access alone grants no migration rights.

## Review a set of receipts offline

The ranked, P-panel, ICP, GTM and email planners write private receipts with
the same six fields. Before requesting approval, check files intended to run
together. Use the original bytes and keep the files private.

```sh
python -m scripts.collection_queue_receipts "$CANARY_RECEIPT" "$REMAINDER_RECEIPT"
```

The command prints each file's SHA-256, slot count and original cap in
micro-USD in argument order, then the combined count and cap. Repeated
batch and slot pairs fail the whole check. For example, a full roster
can already include its canary. The check has no database access. The
owner still approves exact scopes and the live preview checks current
eligibility, holds and prior work.

## Base-skill launch check

On the gateway, stage sibling offers together only when they belong to the
same approved step. Supply each roster and its exact batch ID explicitly.

```sh
python -m scripts.prepare_collection_experiment stage-base-skills \
  --inputs "$INPUTS" --directory "$OFFERS" \
  --batch "$ROSTER_A" "$BATCH_A" --batch "$ROSTER_B" "$BATCH_B"
```

The command checks every installed request under the deployment locks before
publishing the offers. It cannot enable scopes or select slots. After an
interruption, repeat the same staging command to verify existing files and
publish any missing offers. Keep later approvals and their checks separate.

On apply, the operator checks the current gateway over `leadpoet-gateway-ssm`.
The same gateway process must confirm both deployment locks immediately before
and after the native transaction commits. A failed first check rolls back selection.
A lost confirmation after commit raises `SelectionCommitted`. The database has already
selected those windows. Do not submit them again. Check the native audit and confirm
the live release against the original receipts before proceeding.
The gateway must serve the expected release and recognize every request, model, scenario
and schema. Both readers must load the same roster, with the approved inputs installed
and offers staged. A preview alone does not run or replace this check.

A busy deployment returns `DeploymentInProgress` before the queue transaction.
Wait for the operator holding the lock to finish. Leave both lock files in place.
If a check fails, inspect the native audit before continuing. Deploy missing support
through the existing release controllers. Keep all earlier attempts. Never select a
window again to repair an interrupted launch. For a pack, the operator can use
`change_windows` with one exact receipt and expected addition count per window.
A changed window rolls back the whole selection. Each provider call still requires
its own funded claim under the live capacity and incentive controls.

## Release a Muse study in two steps

A study with fixed requests and one pilot review needs two openings: the whole pilot, then all of main. A separate
pull request for each window adds about half an hour. The claim path already holds slots 2 to 19 of every block until
its first two calls are accepted and billed.

What this gives up is a study-wide look after the first pair of every main block. The pilot has to stand in for it.
Keep the extra opening when a fault the pilot could miss would cost more than the delay. Read the full main cap, not the
expected cost, before you choose.

```sh
python -m scripts.muse_study_gate scripts/NNNN-register-STUDY-disabled.sql --pilot-blocks 16 --stage pilot
python -m scripts.muse_study_gate scripts/NNNN-register-STUDY-disabled.sql --pilot-blocks 16 --stage main \
  --export SHA256 --receipts SHA256 --provider MICROUSD --target MICROUSD
```

The command prints a migration from the merged registration. It opens and selects nothing. The main step refuses
to run unless every pilot original is accepted, signed and billed with exactly the figures you verified from the
export. Review the pilot against its card first. Use smaller windows when the design needs them, such as a
sequential stop. If even one pilot call failed, the generated main step refuses. That needs its own reviewed migration
that names the failure.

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

The private scope file is in the collection gateway's `research-receipts`
directory. Future windows require the owner to approve their exact digest,
row count, purpose and combined original cap before the command can use them.

## Inspect progress without selecting work

The existing RDS migration operator can add `--progress` to the private
receipt check. This uses the verified local tunnel in a read-only transaction.
It does not give a queue operator database privileges.

```bash
python -m scripts.collection_queue_receipts --progress --local-port "$PORT" --ca-file "$CA" "$CANARY_RECEIPT" "$REMAINDER_RECEIPT"
```

Supply at most 4,096 distinct slots in one read. Each digest has its own
result. An unregistered, disabled, unselected or cooling window can remain
open while an independent window reaches `verify_export`. That state calls
for verification of the original export, signatures and grades. It does not
authorize new work. The times are observations, never a reason to retry.
Provider charges exclude unknown bills. Unsettled caps are not payments.
Use the signed statements and finalized distributions for miner compensation.

During execution, `pending_calls` counts reservations on live leases with no
receipt yet. They remain in `unpriced_calls` and the reserved amount. Check a
returned call with no price or a missing or expired lease before any recovery.
Job duration percentiles cover terminal attempts. Registration to terminal
also includes the time awaiting selection. The first reservation to last usage
includes transport and all intervening model or tool work. Small windows
usually report the same time for the 95th and 99th percentiles.

## Check payment precision for a small window

Before selecting an isolated canary, estimate the eligible target for each
funding hotkey in one source epoch from comparable settled calls. Job caps
only bound expenditure. Different hotkeys and different epochs cannot share
a weight. Keep funding order and every approved window intact.

For a single paid hotkey and only the residual burn, let `B` be the full
valuation in micro-USD and `T` the summed job targets in the same units.
When burn is largest, the approximate weight before rounding is
`65535 * T / (B - T)`. Values below 0.5 round to zero. At `B = 41898861`,
a target of 228 yields zero. A target of 320 yields one unit. Use
[`derive_arena_weights`](../leadpoet_canonical/arena_weights.py) on the signed
state and the matching finalized registry for the exact float32 conversion,
including ties, multiple payees and other allocations.

When a zero weight is plausible, prefer a window with independently useful
work already earning for the same hotkey. Check again at issuance. Do not
force a funding key, spend to reach a threshold, replace an original request
or release a conditional tail. A nonzero weight does not guarantee a payment.
Check `unweighted_funders` in the [watcher](../scripts/collection_participation_watch.py),
then verify the revealed allocation, finalized miner emission event and stake
delta. A confirmed payment record can contain zero ALPHA.

## Data Factory priority

For guarded releases use the owner purpose prefix `factory: `. The four
[Mini wording](https://github.com/leadpoet/Poet-26B/blob/main/results/cards/mini-factory-wording-2026-12-23.md)
blocks MF9 through MF12 also use this priority by frozen scope. Keep
the existing release checks, exact packs and independent canary review.
Repeating a release reports `already_selected` for lower-priority draws
and cannot promote them.

For ordinary synthetic sources eligible for unattended refill, use a fresh
`factory-` scope ID and the approved purpose prefix `auto-refill: factory `.
Register the native offer and exact reserve as usual. Only the native visit
automatically selects these reserves. Never use this path for guarded evaluations.
Regular windows go first. One background window can wait at rank 3 even
when regular supply is full, so a grant too small for the regular queue can
still serve it. The existing claim checks protect higher ranks and verify
funding. No approval is created on exhaustion.

## Access boundary

Provisioning is owned by the [Secrets Manager template](../deploy/aws/arena-queue-priority-access.yml) (`us-east-1`, account `493765492819`), the [reviewed queue migration](../scripts/844-scoped-queue-priority-operator.sql) and the [access check](../scripts/check_queue_executor_access.sql). The machine secret is `leadpoet/arena/queue-priority`; its read is granted only to the `gavin` and `pranav` sessions of the existing LabOperator role.

## Binding or rotating the machine credential

Bind the machine credential once in the approved DBA provisioning process.
The provisioning principal needs an existing Secrets Manager read grant
for this new secret. The policy's explicit deny applies to other
LabOperator sessions. Use the provisioning process's authenticated AWS SDK
client and existing, verified-TLS DBA connection to the Arena writer.
From the reviewed repository root, run the following operation inside that
process. The SCRAM verifier is derived inside that process. The access check
verifies the locked machine role, its exact membership, the approved
routine and effective privileges on non-system objects, and runs while the
role is still locked; only then is LOGIN set. If it fails, investigate the
grants while the role remains locked. For a rotation, disable the machine
login first: the operation refuses a role that can log in. Keep the secret
and verifier out of command arguments, SQL tracing, exception output, files
and Git.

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

Rerun the access check immediately after committing and after future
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
