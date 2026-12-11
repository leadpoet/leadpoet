# Arena parallel ICP execution

Arena can run the configured ICPs for one model in parallel. The validator uses
one native host route and one route for each verified Webshare proxy. The
change affects execution speed and public web egress. It does not change the
model output contract, scoring, paid provider broker, provider budgets,
validator identity, or wallet use.

Round defaults and bounds (ICP count, promotion margin) are owned by
`lab_arena/contracts.py` and `tests/lab_arena/dynamic_benchmark_environment_test.py`.
Proxy inventory, slot capacity and memory reserves are owned by `lab_arena/proxy_workers.py`,
`lab_arena/runtime_host.py` and `tests/lab_arena/proxy_workers_test.py`.

## Validator configuration

Use indexed settings in the validator environment:

```text
LAB_ARENA_WEBSHARE_PROXY_1=http://USER:PASSWORD@PROXY_IP_1:PORT_1
LAB_ARENA_WEBSHARE_PROXY_2=http://USER:PASSWORD@PROXY_IP_2:PORT_2
```

### Webshare setup for validators

Use your own [Webshare Proxy Server](https://www.webshare.io/proxy-server)
datacenter proxies. In the dashboard, go to **Subscription → My Plan → Proxy
Server → Upgrade** and select:

- **19 US proxies**.
- **1,000 GB bandwidth per month**.
- **High Priority Network**.
- **No Automatic Proxy List Refreshes**, so scheduled refreshes do not replace
  the configured endpoints.

On the **Proxy List** page, select **Username/Password** authentication and
**Direct Connection**. Use the address, port, username and password shown on
each row. The recommended validator configuration is nineteen different US
proxies plus the coordinator's native host route, for up to twenty execution
slots. Actual capacity still depends on available memory and the frozen round
ceiling. Rotating residential proxies are not needed for this setup. Check the
plan options and checkout price before purchase; these can change.

Use `http://` for Webshare's standard direct endpoints, including when the
destination is HTTPS. The host opens a CONNECT tunnel and verifies TLS to the
destination. `https://` instead requires TLS on the proxy endpoint itself;
do not change the scheme merely because the destination uses HTTPS. This
matches [Webshare's direct connection example](https://apidocs.webshare.io/proxy-connection#direct-connection).

Create a private file outside the repository, for example
`$HOME/.config/leadpoet/validator-proxies.env`, containing the indexed settings
above, with your own values. Continue through `LAB_ARENA_WEBSHARE_PROXY_19` for
nineteen proxies. Quote each URL with single quotes. URL-encode special characters
in the username or password, such as `@` as `%40`. Do not paste credentials
into Discord, Git, shell command arguments, or screenshots.

```bash
chmod 600 "$HOME/.config/leadpoet/validator-proxies.env"
export LAB_ARENA_PROXY_ENV_FILE="$HOME/.config/leadpoet/validator-proxies.env"
```

Set that export in the environment used to start your validator. The normal
command does not source an arbitrary `.env` file. The private proxy file is
parsed as data; only the indexed proxy settings are imported. Existing direct
environment values must not conflict with values in the file.

If upgrading from nine proxies, add `LAB_ARENA_WEBSHARE_PROXY_10` through
`LAB_ARENA_WEBSHARE_PROXY_19` to the same private file or service environment.
Check that entries 1 through 9 still match the current Proxy List. Keep the
existing wallet, weight-state and runner paths. Pull the latest `main`, run the
scoring check below with the service's environment, then restart the existing
validator through its normal process manager. Do not start a second process
for the same hotkey. No fixed parallel-worker override is needed.

After the one-time [host setup](arena_normal_validator_weights.md#run-a-validator),
check the exact Python environment and proxy settings before starting:

```bash
python neurons/validator.py --check-scoring-only
python neurons/validator.py \
  --netuid 71 --subtensor.network finney \
  --wallet.name YOUR_WALLET --wallet.hotkey YOUR_HOTKEY \
  --wallet.path /absolute/path/to/YOUR_WALLETS_DIRECTORY
```

The check uses the same existing sudo permission and scoring setup as normal
startup. It verifies the host, proxy connections, distinct exit IPs, and memory
capacity. It does not load a wallet, claim a job, or submit weights. Host rights
and gVisor still need to be installed by the operator once. Keep existing
wallet, journal and runner paths, and run only one process for each hotkey.

## Model web access

The sandbox still has no direct external network route. For new parallel
rounds, it receives a credential-free loopback proxy URL in `HTTP_PROXY`,
`HTTPS_PROXY`, `http_proxy`, and `https_proxy`. Webshare credentials stay in
the validator host process.

These environment variables work with libraries that implement the usual
proxy environment convention. That convention is not universal. The sandbox
also receives `LAB_ARENA_WEB_PROXY_URL` for libraries that need an explicit
proxy argument. For example, a model that uses DDGS must pass this URL through
the proxy option supported by its installed DDGS version if that version does
not use `HTTP_PROXY` and `HTTPS_PROXY` automatically.

One live attempt keeps one exclusive slot and one exit IP until it finishes.
An independently scheduled retry can receive a different slot. Proxy
geography and public-site responses can differ, so parallel and sequential
live research are not expected to return byte-identical evidence. The output
schema and scorer remain identical.

The paid Scrapingdog, Deepline, and OpenRouter paths remain on the existing
broker. More exit IPs can reduce IP-based public-site throttling. They do not
increase account quotas, provider budgets, or paid API allowances.

Paid calls retain the round's existing broker and cost-admission rules. Current
rounds use confirmed per-ICP sourcing spend; pending bills do not reserve
money or block new sourcing. More proxies do not change sourcing budgets,
cost eligibility, provider-call identity or billing reconciliation. See
[cost admission](arena-codex-runtime.md) for the runtime contract.
