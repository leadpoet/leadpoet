# Gamma lead orders

Anyone holding Leadpoet Gamma on netuid 71 can order sales leads. Miners'
OpenRouter and Deepline keys pay the provider calls and are repaid from
emissions at spend × (1 + premium). The lead-finding code is private and runs
in Leadpoet's own runner; everything that decides money is in this repository.

## Boundaries

- `LEADPOET_LEAD_ORDERS_MODE` is `off` by default. `staff` and `shadow` take orders only from `LEADPOET_LEAD_ORDERS_STAFF_HOTKEYS` and charge no Gamma. `shadow` computes and publishes rewards and never weights them. `live` needs Gamma enabled on netuid 71 and an owner-approved change to this section that names the release turning it on.
- Provider calls, including those carrying a person's data, may run on miners' keys (Gavin, Nov 19 2026). The broker uses only keys whose miner accepted the current [miner data terms](gamma-lead-orders-miner-terms.md).
- Delivery files never pass through this repository or the gateway. The private runner delivers them.
- A failed order is never retried automatically. Setting the mode to `off` is the rollback.
- `lab_arena.lead_orders.weights.merge_lane_weights` takes lane weight only from the burn residual of the Arena weight vector. It is not yet called by the validator's weight signer: wiring it in is a separate reviewed change.

Code: `lab_arena/lead_orders/` (policy, money, gamma, keys, broker, receipts,
rewards, weights, service), `gateway/api/lead_orders.py` (routes) and
`scripts/707-lead-orders.sql` (append-only tables and RPCs, RLS on).

## Modes

Keys follow each order's own mode, not the gateway's current mode: only a
`live` order spends miner keys, even after the gateway moves to `live`.
Miners can register keys in `shadow` and `live`. A shadow order's receipt
carries `what_if_rewards_microusd`, the reward its settled spend would have
earned on miner keys. Shadow spend never counts toward the key ranking, so
shadow cannot move the live order of keys.

## Money

Invariants, checked when a policy is loaded; a policy that breaks either is
refused:

- `min_charge_ratio > miner_premium + max_provider_discount`, so a buyer who
  is also a miner can never earn more than they are charged (no farming).
- `min_charge_ratio × spend_ceiling_per_lead_usd ≤ price_per_lead_usd`, so the
  minimum charge never exceeds the hold.

Known limit: the first invariant holds only for the assumed discounts. A miner
whose real provider discount is above `max_provider_discounts` can profit from
ordering against their own keys. `lane_emission_cap` bounds what that can earn
per epoch.

- Late rewards keep the no-farming rule: all rewards on an order stay at or
  below charge × (1 + premium) / `min_charge_ratio`. A delivered order has
  room for them; a failed order, charged only the minimum on its settled
  spend, has almost none, so a late cost on a failed order is mostly not
  repaid (known limit).

## Public API

Hotkey-signed requests carry `X-Hotkey`, `X-Timestamp` (±60 s) and
`X-Signature`, an sr25519 signature over
`METHOD\nHOST\nPATH\nTIMESTAMP\nsha256(body)`. HOST is the gateway's public
host, lowercased (the host of `LEADPOET_LEAD_ORDERS_PUBLIC_BASE_URL`, with a
port only if it is not a default one: `:443` and `:80` are dropped on both
sides), so a signature made for another gateway, such as Arena's, is refused
here. Where a route takes `?since=`, the signature covers the path without the
query.

- Buyers (hotkey-signed): `POST /lead-orders/buyers` `{email, company,
  country, terms_version}`, confirmed by `GET /lead-orders/buyers/confirm?token=…`;
  `GET /lead-orders/balance`; `POST /lead-orders` `{seller, search, leads}` →
  `{order_id, hold_usd}`; `GET /lead-orders/{order_id}`. `POST /lead-orders`
  may carry its own `order_id` (UUID) to make retries safe; the same id with a
  different hotkey or body is 409 `order_id_taken`.
- Miners: `GET /lead-orders/miner-terms` (public), then (hotkey-signed)
  `POST /lead-orders/miner-terms`, `POST /lead-orders/keys`,
  `POST /lead-orders/keys/{key_id}/revoke`,
  `GET /lead-orders/vault-receipts?since=<receipt sequence>` and
  `GET /lead-orders/statement?since=<call sequence>`. `POST /lead-orders/keys`
  without a current acceptance is 403 `miner_terms_not_accepted`.
- Suppressions: `GET /lead-orders/suppressions?since=<sequence>`
  (hotkey-signed; confirmed buyers and miners who signed the current terms,
  else 403 `suppressions_not_allowed`).
- Receipts (public): `GET /lead-orders/receipts/{order_id}`,
  `GET /lead-orders/epochs/{epoch}`, `GET /lead-orders/policies/{version}`.
- Runner (bearer `LEADPOET_LEAD_ORDERS_RUNNER_SECRET`):
  `POST /internal/lead-orders/claim`, `.../{order_id}/heartbeat`,
  `.../{order_id}/finish` and `POST /internal/lead-orders/suppressions`.
- Broker: `/lead-orders/broker/openrouter/*` and `/lead-orders/broker/deepline/*`
  take the one-order token in `Authorization: Bearer <token>`.

## Suppression feed

Hashes are sha256 hex (64 lowercase characters) of:

- `email_sha256`: the trimmed, lowercased email.
- `linkedin_sha256`: the normalised profile URL: trimmed, `http(s)://`, a
  two-letter country subdomain and `www.` stripped, trailing slashes removed,
  lowercased (`https://de.linkedin.com/in/Ada-One/` →
  `linkedin.com/in/ada-one`). This is leadpoet-site's
  `normalizeContactLinkedin`; `lab_arena.lead_orders.suppressions` has the same
  functions in Python.

Known limit: the hashes are unsalted, so a reader who already has someone's
email or profile URL can tell whether that person is suppressed. That is the
feed's purpose. A reader cannot recover an address it does not already have.

## Known limits

- A key registered before the vault is not sealed to it. The broker skips
  it and `vault-receipts` lists it as needing a new seal.
- The suppression hashes are unsalted (see the suppression feed).
- Miners see what Leadpoet calls on their keys. Every call runs on miner keys
  in `live` (Gavin's choice, Nov 20 2026), so a miner can read the request
  shapes, models and Deepline operations in their own provider account. The
  lead-finding code stays private; the method behind it is visible.
- Late costs on a failed order are mostly not repaid (see Money), and a late
  Deepline cost is repaid only when Deepline's answer arrives after finish:
  there is no Deepline read-back.
- The ledger stores no model or operation per call, so the statement cannot
  show them; miners match calls by provider request id instead.
