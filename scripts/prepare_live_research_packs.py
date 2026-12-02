"""Compile hash-bound `live_gtm_research` standing packs, `ResearchGrant`s, scoped env files, and relay commands."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import time
from uuid import UUID

from lab_arena import contracts
from lab_arena.collection_intake import GENERATOR_ROUTES, STANDING_ROUTES
from lab_arena.collection_pool import (
    LIVE_RESEARCH_POOL_SCOPE,
    LIVE_RESEARCH_POOL_TERMS_HASH,
    POOL_PAYMENT_RULE,
)
from lab_arena.collection_research_capture import REQUIRED_APPROVALS, ResearchGrant
from lab_arena.collection_research_pool import SCHEMA, load_research_pack
from scripts.collection_program_schedule import RECOMMENDED_CAPS_MICROUSD
from scripts.collection_relay import validate_command
from scripts.collection_review import read_file
from scripts.prepare_collection_experiment import store_private_json

DEFAULT_RESEARCH_MODELS = (
    "deepseek/deepseek-v4.1-flash-1017",
    "qwen/qwen3.8-27b",
    "mistralai/mistral-large-4-0",
)

# Live research assignments cover both OpenRouter turns and settled Deepline calls under one cap.
DEFAULT_RESEARCH_BUDGET_MICROUSD = {
    "deepseek/deepseek-v4.1-flash-1017": 250_000,
    "nvidia/nemotron-3.5-super-vl": 250_000,
    "qwen/qwen3.8-27b": 300_000,
    "mistralai/mistral-large-4-0": 350_000,
    "deepseek/deepseek-v4-pro-0813": 450_000,
    "moonshotai/kimi-k3.1-pro": 550_000,
}


def _parse_base_lab_arena_env(path: Path | None) -> dict[str, str]:
    if path is None:
        return {}
    raw = read_file(path, maximum=128 * 1024).decode("utf-8")
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        parsed = None
    if parsed is not None:
        if not isinstance(parsed, dict):
            raise ValueError("base gateway environment JSON must be an object")
        return {
            str(k): str(v)
            for k, v in parsed.items()
            if str(k).startswith("LAB_ARENA_")
        }
    out: dict[str, str] = {}
    for raw_line in raw.replace("\x00", "\n").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        name, sep, val = line.partition("=")
        name = name.strip()
        if sep and name.startswith("LAB_ARENA_"):
            out[name] = val.strip().strip("'\"")
    return out


def compile_live_research_packs(
    *,
    research_index: dict,
    prompt: dict,
    registration_id: str,
    miner_hotkey: str,
    owner_coldkey: str,
    models: tuple[str, ...],
    approvals: dict,
    license_specs: dict,
    expires_at: int,
    output_dir: Path,
    budget_microusd: int | None = None,
    cap_overrides: dict[str, int] | None = None,
    seed_prefix: str = "live-gtm-pilot",
    max_cases: int | None = None,
    base_gateway_env: dict[str, str] | None = None,
    gateway_python: str = "python3",
    gateway_remote_dir: Path | None = None,
    gateway_index_path: Path | None = None,
    gateway_prompt_path: Path | None = None,
    gateway_champion_repo: Path | None = None,
    gateway_poet_repo: Path | None = None,
    validator_python: str = "python3",
    validator_champion_checkout: Path | None = None,
    validator_rootfs: Path | None = None,
    validator_dependencies: Path | None = None,
    validator_work_dir: Path | None = None,
) -> list[dict]:
    """Compile verified `collection.licensed-research-pool.v1` packs + `ResearchGrant`s + private relay commands."""
    if not isinstance(research_index, dict) or not research_index:
        raise ValueError("non-empty frozen research index required")
    if str(UUID(registration_id)) != registration_id:
        raise ValueError("invalid registration_id UUID")
    contracts.require_hotkey(miner_hotkey, "miner_hotkey")
    contracts.require_hotkey(owner_coldkey, "owner_coldkey")
    if type(expires_at) is not int or expires_at <= int(time.time()):
        raise ValueError("expires_at must be a future integer Unix timestamp")
    if not models or len(set(models)) != len(models):
        raise ValueError("supply at least one distinct approved generator model")
    for m in models:
        if m not in GENERATOR_ROUTES or m not in STANDING_ROUTES:
            raise ValueError(f"unsupported standing research model: {m}")
    if not isinstance(approvals, dict) or set(approvals) != REQUIRED_APPROVALS:
        raise ValueError("approvals must supply all four required deployment receipt hashes")

    index_sha256 = sha256(contracts.canonical_json(research_index).encode("utf-8")).hexdigest()
    selected_ids = sorted(research_index)
    if max_cases is not None:
        if type(max_cases) is not int or max_cases < 1:
            raise ValueError("max_cases must be >= 1")
        selected_ids = selected_ids[:max_cases]

    packs_dir = output_dir / "packs"
    grants_dir = output_dir / "grants"
    env_dir = output_dir / "env"
    relay_dir = output_dir / "relay"
    remote_root = gateway_remote_dir or output_dir

    overrides = dict(cap_overrides or {})
    compiled: list[dict] = []

    for scenario_id in selected_ids:
        idx_entry = research_index[scenario_id]
        if idx_entry.get("split") != "train":
            raise ValueError(f"research index entry {scenario_id} is outside train split")
        lic = license_specs.get(scenario_id) if isinstance(license_specs, dict) else None
        if not isinstance(lic, dict):
            raise ValueError(f"missing licensed host/ICP spec for {scenario_id}")
        scorer_digest = idx_entry.get("scorer_image_digest")
        if not isinstance(scorer_digest, str) or not scorer_digest.startswith("sha256:"):
            raise ValueError(f"missing scorer_image_digest on {scenario_id}")

        for model in models:
            model_cap = overrides.get(
                model,
                budget_microusd
                if budget_microusd is not None
                else DEFAULT_RESEARCH_BUDGET_MICROUSD.get(
                    model, RECOMMENDED_CAPS_MICROUSD.get(model, 250_000)
                ),
            )
            raw_pack = {
                "schema": SCHEMA,
                "mode": "live",
                "task_scope": LIVE_RESEARCH_POOL_SCOPE,
                "payment_rule": POOL_PAYMENT_RULE,
                "terms_sha256": LIVE_RESEARCH_POOL_TERMS_HASH,
                "registration_id": registration_id,
                "scenario_id": scenario_id,
                "model": model,
                "budget_microusd": model_cap,
                "research_index_sha256": index_sha256,
                "seed": f"{seed_prefix}:{scenario_id}:{model}",
            }
            spec = load_research_pack(raw_pack, prompt)

            grant_doc = {
                "schema": "collection.research-grant.v1",
                "approvals": approvals,
                "batch_id": spec.batch_id,
                "registration_id": registration_id,
                "miner_hotkey": miner_hotkey,
                "owner_coldkey": owner_coldkey,
                "terms_sha256": LIVE_RESEARCH_POOL_TERMS_HASH,
                "scenario_id": scenario_id,
                "icp_sha256": lic["icp_sha256"],
                "model": model,
                "expires_at": expires_at,
                "hosts": lic["hosts"],
                "deepline_requests": lic.get("deepline_requests") or [],
            }
            grant_hash = contracts.document_hash(grant_doc)
            grant = ResearchGrant(grant_doc, grant_hash)
            grant.active()

            pack_path = packs_dir / f"{spec.batch_id}.json"
            grant_path = grants_dir / f"{spec.batch_id}.grant.json"
            env_path = env_dir / f"{spec.batch_id}.env.json"

            remote_grant_path = (remote_root / "grants" / f"{spec.batch_id}.grant.json")
            scoped_env = {
                **(base_gateway_env or {}),
                "LAB_ARENA_COLLECTION_MODE": "live",
                "LAB_ARENA_COLLECTION_RESEARCH_GRANT_FILE": str(remote_grant_path),
                "LAB_ARENA_COLLECTION_RESEARCH_GRANT_SHA256": grant.sha256,
            }

            store_private_json(pack_path, raw_pack)
            store_private_json(grant_path, grant.document)
            store_private_json(env_path, scoped_env)

            relay_file = None
            if (
                gateway_index_path
                and gateway_prompt_path
                and gateway_champion_repo
                and gateway_poet_repo
                and validator_champion_checkout
                and validator_rootfs
                and validator_dependencies
                and validator_work_dir
            ):
                remote_pack = remote_root / "packs" / f"{spec.batch_id}.json"
                remote_env = remote_root / "env" / f"{spec.batch_id}.env.json"
                gw_cmd = [
                    gateway_python,
                    "-m",
                    "scripts.run_locked_collection",
                    "--batch",
                    str(remote_pack),
                    "--prompt",
                    str(gateway_prompt_path),
                    "--research-case-index",
                    str(gateway_index_path),
                    "--champion-repo",
                    str(gateway_champion_repo),
                    "--poet-repo",
                    str(gateway_poet_repo),
                    "--environment-file",
                    str(remote_env),
                    "--research-stdio",
                    "--max-jobs",
                    "1",
                ]
                val_cmd = [
                    validator_python,
                    "-m",
                    "scripts.collection_research_worker",
                    "--champion-checkout",
                    str(validator_champion_checkout),
                    "--rootfs",
                    str(validator_rootfs),
                    "--image-digest",
                    scorer_digest,
                    "--dependencies",
                    str(validator_dependencies),
                    "--work-dir",
                    str(validator_work_dir),
                ]
                validate_command(gw_cmd)
                validate_command(val_cmd)
                relay_path = relay_dir / f"{spec.batch_id}.commands.json"
                store_private_json(relay_path, {"gateway": gw_cmd, "validator": val_cmd})
                relay_file = str(relay_path)

            compiled.append(
                {
                    "batch_id": spec.batch_id,
                    "scenario_id": scenario_id,
                    "model": model,
                    "budget_microusd": model_cap,
                    "grant_sha256": grant.sha256,
                    "pack_file": str(pack_path),
                    "grant_file": str(grant_path),
                    "env_file": str(env_path),
                    **({"relay_commands_file": relay_file} if relay_file else {}),
                }
            )
    return compiled


def cli(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--research-index", type=Path, required=True)
    p.add_argument("--prompt", type=Path, required=True)
    p.add_argument("--registration-id", required=True)
    p.add_argument("--miner-hotkey", required=True)
    p.add_argument("--owner-coldkey", required=True)
    p.add_argument("--approvals-file", type=Path, required=True)
    p.add_argument("--license-spec", type=Path, required=True)
    p.add_argument("--expires-at", type=int, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument(
        "--model",
        action="append",
        choices=tuple(STANDING_ROUTES),
        default=[],
        help="Approved standing generator model (repeatable; defaults to fast 3-teacher research trio)",
    )
    p.add_argument("--budget-microusd", type=int, default=None)
    p.add_argument("--cap-for", action="append", default=[], metavar="MODEL=MICROUSD")
    p.add_argument("--seed-prefix", default="live-gtm-pilot")
    p.add_argument("--max-cases", type=int, default=None)
    p.add_argument("--gateway-base-env-file", type=Path, default=None)
    p.add_argument("--gateway-remote-dir", type=Path, default=None)
    p.add_argument("--gateway-index-path", type=Path, default=None)
    p.add_argument("--gateway-prompt-path", type=Path, default=None)
    p.add_argument("--gateway-champion-repo", type=Path, default=None)
    p.add_argument("--gateway-poet-repo", type=Path, default=None)
    p.add_argument("--validator-champion-checkout", type=Path, default=None)
    p.add_argument("--validator-rootfs", type=Path, default=None)
    p.add_argument("--validator-dependencies", type=Path, default=None)
    p.add_argument("--validator-work-dir", type=Path, default=None)
    args = p.parse_args(argv)

    models = tuple(dict.fromkeys(args.model)) if args.model else DEFAULT_RESEARCH_MODELS
    overrides: dict[str, int] = {}
    for entry in args.cap_for:
        model, sep, val = entry.partition("=")
        if model not in STANDING_ROUTES or not sep or not val.isdecimal() or model in overrides:
            raise ValueError("invalid or duplicate --cap-for override")
        overrides[model] = int(val)

    compiled = compile_live_research_packs(
        research_index=json.loads(read_file(args.research_index, maximum=32 << 20)),
        prompt=json.loads(read_file(args.prompt)),
        registration_id=args.registration_id,
        miner_hotkey=args.miner_hotkey,
        owner_coldkey=args.owner_coldkey,
        models=models,
        approvals=json.loads(read_file(args.approvals_file)),
        license_specs=json.loads(read_file(args.license_spec, maximum=32 << 20)),
        expires_at=args.expires_at,
        output_dir=args.output_dir,
        budget_microusd=args.budget_microusd,
        cap_overrides=overrides,
        seed_prefix=args.seed_prefix,
        max_cases=args.max_cases,
        base_gateway_env=_parse_base_lab_arena_env(args.gateway_base_env_file),
        gateway_remote_dir=args.gateway_remote_dir,
        gateway_index_path=args.gateway_index_path,
        gateway_prompt_path=args.gateway_prompt_path,
        gateway_champion_repo=args.gateway_champion_repo,
        gateway_poet_repo=args.gateway_poet_repo,
        validator_champion_checkout=args.validator_champion_checkout,
        validator_rootfs=args.validator_rootfs,
        validator_dependencies=args.validator_dependencies,
        validator_work_dir=args.validator_work_dir,
    )
    print(
        json.dumps(
            {
                "packs": len(compiled),
                "models": list(models),
                "batches": [item["batch_id"] for item in compiled],
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(cli())
