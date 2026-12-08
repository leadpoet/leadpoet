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

The gateway confirms the active policy digest on every check and call over
the measured HTTPS destination. Each response must echo a fresh random nonce.
An outdated Phala volume alone cannot replay a revoked route. The gateway is
the separate freshness authority. If both stores roll back, an unexpired
policy can still replay. Keep the gateway directory on durable storage,
outside Phala. Use one authoritative gateway store. Do not enable independent
replicas with stale copies. If that store is restored, stop dispatch and
reconcile every policy with the owners' signed archive before reopening it.

Before activation pin both public keys, rebuild the image, refresh the compose
measurement and pass attestation and Safe approval. See the
[provider rollout procedure](gamma-lead-order-vault.md#provider-changes).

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

Provision `/var/lib/leadpoet/tool-registry` outside the checkout, writable
only by the installer. Set the group to the gateway services' read group
and the directory mode to `2750` so new policies inherit that group. The
installer writes signed policies with mode `0640`. Before enabling anything,
set `INSTALLER`, `READ_GROUP`, `ARENA_USER` and `MARKET_USER` from the
actual service configuration. For a fresh directory run the following on
the gateway. For an existing directory check its ownership and mode first,
preserving all existing policy files.

```bash
set -eu
dir=/var/lib/leadpoet/tool-registry
if [ ! -e "$dir" ]; then
  sudo install -d -o "${INSTALLER:?}" -g "${READ_GROUP:?}" -m 2750 "$dir"
fi
test ! -L "$dir"
test "$(stat -c '%U:%G:%a' "$dir")" = "${INSTALLER:?}:${READ_GROUP:?}:2750"
probe=$(sudo -u "$INSTALLER" mktemp "$dir/.probe.XXXXXXXX")
trap 'sudo -u "$INSTALLER" rm -f -- "$probe" "$probe.ready"' EXIT
sudo -u "$INSTALLER" chmod 0640 "$probe"
sudo -u "$INSTALLER" mv -- "$probe" "$probe.ready"
for reader in "${ARENA_USER:?}" "${MARKET_USER:?}"; do
  sudo -u "$reader" test -r "$probe.ready"
done
```

Stop if a check fails. Only the installer needs write access. Add
`--tool-registry` to the existing `configure_lab_arena_production.py
--standing-vault enabled --vault-caller-token-fd FD` operation. Check the
proposed change before applying it. The production command persists only
this fixed path as `LEADPOET_TOOL_REGISTRY_DIR`. Refresh the gateway cache,
run the Arena API startup check and use the canonical gateway restart.
Disabling the standing vault makes retained policies inactive. Reconcile
them before reenabling. Run installation with the same protected environment.

```bash
python scripts/endpoint_registry.py install --input signed.json
```

Install once on the authoritative Linux gateway. The installer serializes
updates by scope, rejects lower or conflicting versions even after expiry,
durably replaces the active signed document, then confirms the pinned vault.
A failed acknowledgment can leave the newer policy active. Never roll it back.
Retry an interrupted installation with the same document. Keep expired and
revoked documents as version history. A higher version with an empty route
list revokes the scope. Confirm rejection with a previously valid request
before declaring revocation complete. Already authorized requests can finish.
A missing, expired, malformed or unreachable gateway policy blocks new calls.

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
