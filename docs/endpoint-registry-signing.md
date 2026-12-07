# Durable endpoint registry

The endpoint registry is a signed allowlist for data-tool routes. It lets the
vault accept a reviewed route set without putting provider credentials in the
gateway or allowing arbitrary destinations. OpenRouter, Deepline and
DecisionModels stay on their measured, provider-specific policies. The
registry accepts other data-tool providers only.

Every policy contains a provider, exact host, key placement, two sorted
Ed25519 public keys, a version, issue and expiry times, and up to 64 exact
`GET` or `POST` paths. An empty route list is a signed revoke. Policies expire
after at most 365 days. A GET route may include an optional sorted allowlist of
query field names. Query strings, fragments, wildcards and redirects are not
represented by a route.

Signatures cover the domain prefix in `signing_bytes` and canonical JSON with sorted keys and compact separators.
Both operators sign those exact bytes. The final document contains exactly two
`<128 lowercase hex>` entries sorted in the same order as the two public keys.
Verification checks the policy, time window,
provider scope, signer order and both Ed25519 signatures.

## Release gate

Keep this disabled until the deployment has an independent freshness check
for the latest signed version. Restoring a prior volume can replay a revoked
policy until expiry. A release must also pin both public keys, rebuild the
image, refresh the compose measurement and pass attestation and Safe approval.

## Offline workflow

The release template disables this feature. For the initial measured release,
each owner independently creates and holds one Ed25519 key. On separate
trusted machines, use a protected key directory and run the following once.

```bash
umask 077
openssl genpkey -algorithm ED25519 -out operator.pem
openssl pkey -in operator.pem -pubout -outform DER | tail -c 32 | od -An -tx1 | tr -d ' \n'
```

Exchange only the two 64-character public values. Verify both out of band.
Pin them as a literal comma-separated pair in ascending order in
`LEAD_ORDER_REGISTRY_SIGNERS` in the reviewed compose file. Never source
this value from an untrusted policy. Use the [existing Safe release procedure](gamma-lead-order-vault.md#releasing).
Changing the authority requires a fresh measured release. A new policy under
that authority does not. The boot identity advertises the pins as `tool_registry_v1`.

Set PUBLIC_A and PUBLIC_B to those values. Start at version 1 and increment
for each renewal, update or revocation. The default term is 90 days.
Review the vendor contract, path, payload and cost semantics before signing.
Run the signing CLI from a checkout containing the gateway tool definition.
Unknown tools can only be signed for revocation. Query-key tools such as Hunter
and ZeroBounce remain on their existing measured routes.
The gateway must still implement the operation, its charge calculation and
privacy classification. Never sign a generic proxy, credential echo, delayed
job, account mutation or billing path. The vault does not interpret arbitrary
vendor JSON or independently settle the tool market ledger.

```bash
python scripts/endpoint_registry.py prepare \
  --provider harvestapi --host api.harvestapi.io --auth x-api-key \
  --signer "$PUBLIC_A" --signer "$PUBLIC_B" \
  --route POST /v2/search --output policy.json
```

For a GET route, repeat `--query PATH FIELD` for each allowed field. Omitting
the option allows no query fields.

Each operator signs with a private PEM file that is owner-readable only.
The command never prints or stores private key material.

```bash
python scripts/endpoint_registry.py sign \
  --input policy.json --private-key operator-a.pem --output signed-a.json
python scripts/endpoint_registry.py sign \
  --input signed-a.json --private-key operator-b.pem --output signed.json
python scripts/endpoint_registry.py verify --input signed.json
```

For parallel signing, have each owner sign the same unsigned policy, then use
`combine --policy policy.json --signature signed-a.json --signature signed-b.json --output signed.json`.
Keep the final signed document for recovery. Signers do not need gateway credentials.

## Install and revoke

On the gateway, configure an absolute `LEADPOET_TOOL_REGISTRY_DIR` owned by
the service user. Install with the existing vault caller environment.

```bash
python scripts/endpoint_registry.py install --input signed.json
```

Installation confirms the version and digest with the pinned vault before
atomically replacing the local file named by the scope hash. Run it on each
gateway. Repeat the identical document after a partial failure. Lower versions
and conflicting documents at the same version fail closed. An empty route
list at a higher version revokes that scope. Send that policy to every vault
and gateway. Deleting a file alone does not revoke a previously signed policy.

The named volume holds only the scope hash, latest version and policy digest.
Keep it across restarts. A newly provisioned VM or restored disk may lack
the latest version. Drain traffic and replay the latest signed documents
including revocations before admitting traffic. This local database does not
prove freshness against a full disk rollback. Already dispatched calls can finish.

## Miner opt-in

On a verified boot, extract the reviewed scope and seal a dedicated data-tool key.
For example, with a policy for an enabled tool and the correct wallet configured:

```bash
umask 077
jq '.policy.scope' signed.json > scope.json
python -m lead_order_vault.cli seal --provider "$TOOL" --hotkey "$HOTKEY" --scope-file scope.json > sealed.json
jq -er .envelope sealed.json > envelope.txt
python -m lab_arena.tool_market.miner --url "$GATEWAY" terms
python -m lab_arena.tool_market.miner --url "$GATEWAY" register --tool "$TOOL" --scope-file scope.json --envelope-file envelope.txt --daily-cap-usd 5
```

The miner authorizes both operators to update routes within that exact vendor,
host and authentication scheme. Changing those fields requires resealing.
The gateway checks the catalog, existing daily cap, signed terms, reservations
and settlement. A new vendor without a measured balance probe starts unchecked.
Existing account probes remain limited to their original measured destinations.
Only HTTPS data operations with Bearer, X-Key or X-API-Key are supported.
