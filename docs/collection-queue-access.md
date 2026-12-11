# Queue priority through existing AWS sign-in

Gavin (`gavin` or `gavin-admin`) and Pranav (`pranav`) use the existing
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

The private scope file is in the collection gateway's `research-receipts`
directory. Future windows require the owner to approve their exact digest,
row count, purpose and combined original cap before the command can use them.

## Access boundary

Provisioning is owned by the [Secrets Manager template](../deploy/aws/arena-queue-priority-access.yml) (`us-east-1`, account `493765492819`), the [reviewed queue migration](../scripts/844-scoped-queue-priority-operator.sql) and the [access check](../scripts/check_queue_executor_access.sql). The machine secret is `leadpoet/arena/queue-priority`; its read is granted only to the `gavin` and `pranav` sessions of the existing LabOperator role.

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
