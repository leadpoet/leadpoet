# Subnet 71 tool market

The Subnet 71 tool market sells metered access to go-to-market (GTM) data tools.
Miners supply the vendor keys and set a price per unit. Agents and buyers
pay in Gamma and call one API. Gamma is Subnet 71's on-chain spending: what a
buyer's hotkey spent to the market's Gamma service on netuid 71
(`GammaSpent`). Each call selects an eligible key from the price-ranked book, subject to health, privacy, price and budget limits. The attested vault and the vendor execute the request.

Behaviour is owned by `lab_arena/tool_market/` and `gateway/api/tool_market.py`, with tests in `tests/tool_market/`.

## Publishing the service

To publish it (ops, once per service hotkey):

1. The subnet owner turns Gamma on (`sudo_set_subnet_gamma_enabled`).
2. The service hotkey holds a validator permit on netuid 71, or is the
   owner hotkey.
3. Its coldkey runs `btcli tx set-service --netuid 71 --url
   https://<gateway>/tool-market/services.json`, and `btcli query services
   --netuid 71` shows it.
4. Before a hotkey swap, list the new hotkey in `publishers` too.

## Privacy

A miner owns the vendor account behind their key, so whatever that vendor
shows its account owner, the miner can see. The vault protects the key, not
the request.

- Each tool states its `request_privacy` in the catalog and its book:
  `visible` when the vendor documents a request history, `unverified` when
  it does not (treat it as visible), and `private` only after Leadpoet checks
  a vendor account itself (`REQUEST_PRIVACY` in `catalog.py`).
- Miners who sign a private-supply agreement, promising not to read buyers'
  requests, are listed in `LEADPOET_TOOL_MARKET_PRIVATE_SUPPLIERS`. Leadpoet
  can be one of them.
- A call with `"private": true` goes only to those miners' keys, or to a tool
  marked `private`. The book marks which asks can serve one.
- This lowers the risk; it does not remove it. The vendor still holds the
  data.

## Storage

Migration 770 creates the tool ledger. Migration 771 links supplier earnings to signed emission targets. See [emission reconciliation](gamma-emission-reconciliation.md).

## Economics

The 10% markup on the ask is about 9.09% of buyer spend before operating costs. It does not establish cash revenue for the platform. Only vendor spend actually displaced improves Leadpoet's gross margin, assuming unchanged customer pricing and quality.

## Known limits

- **Supplier compensation is denominated in subnet emissions.** Reconcile settled calls by epoch and miner using [the accrual report](../scripts/tool_market_accruals.sql). Confirm the validator payout on chain before treating a receivable as paid. The marketplace may use only emission capacity left after the experiment lab's full allocation.
- **A missed epoch repeats the last supplier targets.** The chain keeps
  paying each validator's last weights until new ones land, but the ledger
  counts an accepted allocation once. If an epoch's state is not published
  or its weights do not land, the previous suppliers are paid again.
  Scheduling continues each epoch on its own (only tool-market mode off
  stops it, and buying with it), so reconcile each distribution's measured
  miner alpha by hand. `scripts/verify_tool_market_emission.py` checks only
  a signed state's first distribution, so it cannot see a repeat.
- **The vendor's answer sets the usage.** Prospeo's free-match rule is
  read from its docs, not a bill; check it against a miner's statement
  before scaling.
- **One hotkey per miner is assumed.** The own-key rule, the daily caps
  and the 30-day registration limit are per hotkey. A miner with several
  hotkeys can buy from themselves.
- **A running vault is trusted until it restarts.** The gateway checks the
  vault's keys against the KMS on each connect, and only an approved build
  gets those keys. Removing an approval on Base does not stop a vault
  already running; its owner stops it.
- **Exa's cost is an estimate**, in Exa's own word for `costDollars`.
- **Many buyers can still hold a key's cap or the call threads.** Four
  buyers causing unknown usage can keep a key out of its book for a day,
  and four buyers with slow calls can fill the call threads. Each needs its
  own funded hotkey; rate limits per coldkey would close this.
- **A buyer can use up a key's vendor rate limit.** Answers that find
  nothing, and requests the vendor refuses, are free, so one buyer with 8
  calls in flight can hold a key at a small rate limit. Other buyers' calls
  then move to the next key at no cost, and the key goes to the back only
  once 3 buyers see a 429. A minimum charge per answered call would close
  this.
- **The vault checks a key before the 30-day rule is read.** A hotkey at
  its limit still gets one vendor check per tool a minute, which tells it
  whether a key is live. The miner sealed the key, so it holds it already;
  the check adds only Leadpoet's address. A read-only 30-day check before
  the vault would close this.
- **Reads that grow.** A balance reads every tab the buyer ever opened (a
  btauth/1 call is a tab of its own), every signed request keeps a nonce
  row for good, and the book and each reserve sum each key's last 24 h of
  calls, which grows with daily volume. Fine at launch volumes; keep
  running totals, partition the nonces by day, and cache the public
  catalog and books, before they grow.
- **A store outage after the vendor answers loses the answer.** The
  market settles again once (a settlement already written comes back as
  written); if the store is still down, the call is `503 store_unavailable`
  with its `call_id`, which may have been charged. `/usage` shows the
  outcome once the call is 11 minutes old; a retry before then can pay
  twice unless it reuses the call's `request_id`. A tab whose opening answer is lost this way answers with its `token`:
  keep it, since an open still in flight ends within the store's 30 s
  statement timeout. After a minute `GET /tool-market/tab` shows whether it
  opened, and `POST /tool-market/tab/close` frees its budget.
- **A lost API key holds its budget until it expires.** Only its token
  closes it, and the CLI makes 30-day keys by default; a signed "close my
  keys" route would let a buyer free a lost one.
- **A balance read is public and needs no funds.** Each costs a few chain
  reads (a reading row only when the total changed). It shares 4 threads
  with the catalog and books (which read the subnet snapshot, cached a
  minute, and answer `503 chain_unavailable` without it) and one chain read
  with hotkeys that have no credit yet; rate-limit them and signed calls at
  the edge before opening them widely.
- **One publisher hotkey.** The services document lists only the current
  service hotkey, and credit counts only spend there. A swap needs both
  listed, and credit read at both, before it happens.
- **Only sr25519 hotkeys sign.** A btauth request with `X-Bittensor-Crypto`
  set is refused.
- **Anyone can fill the vault's connections.** It serves at most 128 at
  once, and one that sends nothing holds its slot for 10 s, so a stranger
  can keep every call at `503 no_supply` (nothing is charged). Limit the
  vault port to the gateway's egress, leaving only `/v1/identity` public.
- **No vault receipts for miners.** Calls do not yet keep the vault's
  signed receipts, so miners cannot check Leadpoet's reports against the
  vault. Lead orders keep them; this lane can add them the same way.
- **Ask increases apply at once.** A buyer who cares sends
  `max_ask_microusd`; a delay on increases can follow.
- **A key's budget is fixed.** Gamma spent later does not raise an open
  key's budget; create another key.
- **The terms name no governing law.** Subnet 71 has no legal entity
  yet; add one when an entity exists.
- **Lead orders still exist.** They stay as they are, and off. Retiring them
  is a separate decision.

## Adding a tool

A tool is data, not a new code path:

1. One `Operation` per endpoint in `lab_arena/tool_market/catalog.py`:
   method, URL, unit, maximum units per call, allowed parameters, how to
   count what the vendor charged, and one line on what it `does`. A vendor
   whose status codes mean something else, such as an error inside a 200,
   names a `real_status` reader.
2. One `Tool` entry in `lead_order_vault/tools.py`: the host, where the key
   goes (a header, with or without `Bearer`, or a query parameter), which
   routes it may call, and its free balance check. For explicitly enrolled
   header-authenticated data tools, the [signed route registry](endpoint-registry-signing.md)
   lets an enabled vault accept a new gateway catalog entry without rebuilding
   the image. Legacy envelopes use only the measured list. New authentication
   methods, account probes and billing protocols still need review and a build.
3. Its `REQUEST_PRIVACY` entry in `catalog.py`: `unverified` until Leadpoet
   checks the vendor's account terms.
