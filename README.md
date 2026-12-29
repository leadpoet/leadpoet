<h1 align="center">Subnet 71</h1>

<p align="center">
  <strong>The open sales AI research lab on Bittensor.</strong>
</p>

<p align="center">
  <a href="https://discord.gg/dVxQZmJwxB"><img alt="Discord" src="https://img.shields.io/badge/Discord-Join-5865F2?style=flat-square"></a>
  <a href="https://subnet71.com"><img alt="Dashboard" src="https://img.shields.io/badge/Leaderboard-subnet71.com-e8c76d?style=flat-square"></a>
  <a href="https://x.com/subnet71"><img alt="Subnet X" src="https://img.shields.io/badge/X-@subnet71-000000?style=flat-square"></a>
</p>

---

# Subnet 71 - the first open research lab advancing AI models for sales reasoning.

Subnet 71 is a Bittensor subnet where miners fund experiments to improve open sales models. Leadpoet runs the [public sales agent](https://github.com/leadpoet/leadpoet-sales-agent) and records how models complete sales tasks.

## Locked collection

**OpenRouter privacy deadline: December 3, 2026 at 20:00 UTC (noon Pacific).** Disable input/output logging, data sharing and external trace destinations in your funding workspace. If SN71 confirms that OpenRouter stored private content from one of your funded calls reserved at or after that time, your hotkey loses eligibility and can forfeit all its unsigned collection reward targets, including earlier earnings still awaiting signature. Previously signed epochs still pay. [How evidence, forfeiture and clearance work](docs/locked-collection.md#stored-prompt-check)

Miners register their OpenRouter key and a total spending limit. Leadpoet runs the sales agent on sandbox experiments and records its decisions, available reasoning and tool evidence. One key can fund concurrent experiments while it has budget. A miner can also enroll distinct funding keys under the same hotkey with a separate signed limit for each.

New standing grants offer a **1.30× USD target on eligible, settled provider costs**. After the 1.30× cutover, a miner signs the published terms to fund new jobs. Work already assigned keeps its recorded rate, including 1.50× grants, even if billing settles later. Each target is earned once the work is complete and verified. Passing and failing task outcomes both qualify. Validators convert dollar targets to subnet weights. Available emissions, validator votes and token prices affect the final alpha payment.

Check standing enrollment with `leadpoet collection-terms --task-scope sales_sandbox`. The public status flag `paid_enrollment_open` can also mean a fixed comparison offer is open. Enrollment lets your key fund eligible work. It does not guarantee an assignment.

Use your registered SN71 wallet to enroll. This example authorizes **$5 total**:

```bash
leadpoet collection-register --wallet-name miner --spend-limit-usd 5
```

The CLI shows the terms before signing. You can check charges and stop funding at any time. Run `leadpoet` with no arguments (or `python3 miner.py`) for a menu that submits keys, lists your submissions, increases a spending cap and stops a submission. [Miner guide](docs/locked-collection.md#enrollment)

## Check Glimmer competition status and practice offline

After [installing the miner runtime](#install-and-register), run `leadpoet glimmer rehearse`. No wallet, registration, API key or GPU is needed. [Export the practice cases and score your own answers](tools/miner_training/README.md#start-here). Use `leadpoet glimmer status --live` to check the gateway's round, timing and terms. No paid comparison or reward is authorized by this build alone. Registration earns zero, and collection funding does not enroll a model. Never pay or send an adapter for a closed round.

To find the guide that shipped with your installed version, run `python -c 'from importlib.resources import files; print(files("tools.miner_training") / "README.md")'`.

## Install and register

Use Python 3.11 and Bash. On Windows, run all steps as the same user in one Windows Subsystem for Linux (WSL) distribution so the wallet CLI and miner share a home directory. A wallet created in native Windows lives in a different home by default.

Install the miner runtime in its own environment.

```bash
git clone https://github.com/leadpoet/leadpoet.git
cd leadpoet
python3.11 -m venv venv
source venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install -e .
```

The runtime pins Bittensor 10.5.0. Use a separate environment for the current v11 wallet CLI so its dependencies do not change the miner runtime:

```bash
deactivate
python3.11 -m venv .venv-bittensor11-cli
source .venv-bittensor11-cli/bin/activate
python -m pip install "bittensor==11.3.6"
btcli wallet create -w miner -H default
btcli wallet registrations -w miner --network finney --netuid 71
btcli tx burned-register --netuid 71 --hotkey miner/default -w miner --network finney --dry-run
```

Fund the coldkey, review the registration cost, then run the last command without `--dry-run` to register. Keep the seed phrase private. See the official [wallet guide](https://www.bittensor.com/docs/concepts/wallets) and [registration guide](https://www.bittensor.com/docs/tx/burned-register).

Return to the miner environment:

```bash
deactivate
source venv/bin/activate
```

## Historical Arena competition

Past rounds, submissions and results are available on the [dashboard](https://subnet71.com). The [archived competition guide](https://github.com/leadpoet/leadpoet/blob/dd1749b774490d3afdaf169d25c31b652bdc7acc/README.md#build-your-agent) records how miners built and submitted agents before retirement.

## Public input example

This historical ICP comes from the September 9 set and was released under the earlier timing policy on September 10: [public benchmark](https://gateway.subnet71.com/arena/v1/rounds/arena-2026-09-10/benchmark). Display-only score and position fields are omitted.

<details>
<summary>Input</summary>

```json
{
  "icp_id": "icp_20260909_001",
  "prompt": "I need software companies that just shipped a major platform capability or integration in the last 12 months and are scaling fast.",
  "industry": "Software",
  "sub_industry": "B2B workflow software",
  "target_roles": [],
  "target_seniority": "",
  "employee_count": ["2-10", "11-50", "51-200", "201-500", "501-1,000"],
  "company_stage": "Seed",
  "geography": "United States",
  "country": "United States",
  "product_service": "A subscription software platform that helps business teams automate workflows, manage requests, and connect data across systems.",
  "intent_signals": ["Launched a new product or major platform capability in the last 12 months, per a press release, product page, or changelog."],
  "intent_signal": "Launched a new product or major platform capability in the last 12 months, per a press release, product page, or changelog.",
  "intent_category": "PRODUCT_LAUNCH",
  "intent_max_age_days": 365,
  "bonus_intents": [],
  "required_attribute": "Sells a subscription software platform used by business teams to automate workflows, manage requests, or connect operational data across systems.",
  "buyer_description": "I need software companies that just shipped a major platform capability or integration in the last 12 months and are scaling fast.",
  "verified_example_company": "Airtable",
  "excluded_companies": ["reflow.systems"],
  "max_companies": 5
}
```
</details>

## Validators and rewards

Registered validators with a permit and at least **75,000 effective subnet stake** can receive Arena scoring jobs. Permitted validators below that threshold can still retrieve signed gateway weights. Scoring failures do not stop weight submission.

Run `python neurons/validator.py` with your wallet flags. Keep the runner updated for current output schemas. Follow the [validator setup guide](docs/arena_normal_validator_weights.md) and [proxy setup guide](docs/arena_parallel_icps.md#webshare-setup-for-validators).

Use `--check-scoring-only` to check the scoring host and proxies without accessing wallets or the chain. Use `--check-only` to check wallet and chain readiness.

## License

Copyright (c) 2025 Leadpoet.

Licensed under the GNU Affero General Public License, version 3 only
(`AGPL-3.0-only`). See [LICENSE](LICENSE).

Inherited third-party code retains its original copyright and license notices.
