# Durable endpoint registry

The endpoint registry is a signed allowlist for data-tool routes. It lets the
vault accept a reviewed route set without putting provider credentials in the
gateway or allowing arbitrary destinations. OpenRouter, Deepline and
DecisionModels stay on their measured, provider-specific policies. The
registry accepts other data-tool providers only.

Every policy contains a provider, exact host, key placement, two sorted
Base Safe owner addresses, a version, issue and expiry times, and up to 64 exact
`GET` or `POST` paths. An empty route list is a signed revoke. Policies expire
after at most 365 days. A GET route may include an optional sorted allowlist of
query field names. Query strings, fragments, wildcards and redirects are not
represented by a route.

The existing wallets approve one Safe message. No key generation or export
is needed. The vault checks the Safe v1.5 EIP-712 domain on Base (8453), the
Phala app, canonical policy and two distinct EOA signatures in ascending
address order. Contract signatures and preapproved hashes are rejected.
The release itself still needs the separate Safe addComposeHash transaction.

## Release gate

The gateway confirms the active policy digest on every check and call over
the measured HTTPS destination. Each response must echo a fresh random nonce.
An outdated Phala volume alone cannot replay a revoked route. The gateway is
the separate freshness authority. If both stores roll back, an unexpired
policy can still replay. Keep the gateway directory on durable storage,
outside Phala. Use one authoritative gateway store. Do not enable independent
replicas with stale copies. If that store is restored, stop dispatch and
reconcile every policy with the owners' signed archive before reopening it.

The measured image pins the two owners of
[the vault Safe](https://app.safe.global/home?safe=base:0x1CdeB07437b4ABE4c5D7714641f6d3b319F37aA1).
Before publishing a policy, the installer checks the app owner, chain, Safe
domain, owner set and threshold at one Base block. The boot advertises the
pair as `tool_registry_v1`. The gateway independently checks Base during
installation and on first use of each policy. Successful owner checks last
at most five minutes. An unavailable Base RPC blocks the next required check.
Policy revocations are checked on every use. Pause dispatch and revoke scopes before rotation.
A different pair requires a new measured release and new miner opt-in.
Follow the [provider rollout](gamma-lead-order-vault.md#provider-changes).

## Approve a policy

Start at version 1 and increment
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
  --route POST /v2/search --output policy.json
```

For a GET route, repeat `--query PATH FIELD` for each allowed field. Omitting
the option allows no query fields.

Run `python scripts/endpoint_registry.py message --input policy.json > message.txt`.
Submit the exact text without a trailing newline through a Safe-connected app
as a Safe message on Base. Both owners should check the displayed app, Safe,
provider, routes and expiration before signing in their wallets. Only public
route metadata belongs in the message. The second owner can confirm under
Transactions → Messages. See [Safe messages](https://docs.safe.global/sdk/protocol-kit/guides/signatures/messages).

Use the two-owner Safe message signature (two concatenated 65-byte signatures)
or repeat `--signature` once per owner. Keep the final file for recovery.

```bash
python scripts/endpoint_registry.py combine --policy policy.json --signature "$SAFE_SIGNATURE" --output signed.json
python scripts/endpoint_registry.py verify --input signed.json
```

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
