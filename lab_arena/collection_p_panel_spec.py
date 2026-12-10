"""Identity and finite slots for the P-panel component gap read: Sonnet against untuned Mini.

Two stages, as Poet-26B `docs/component-gap-read.md` froze them: the 40-unit price check (ten
units per panel) and the 760 remaining units. Each unit runs once on each arm; slot 2n is Sonnet
and slot 2n+1 is Mini on the same unit, so canary slots 0 and 1 are one matched pair.
"""

from __future__ import annotations

from functools import lru_cache
from hashlib import sha256
import json

from lab_arena import p_panel_campaign as campaign
from lab_arena import p_panel_cases as bank
from lab_arena import ranked_campaign as route
from lab_arena.collection_pool import POOL_PAYMENT_RULE, POOL_TERMS_HASH

SCHEMA = "collection.p-panel-evaluation.v1"
EXPERIMENT = "prospecting-component-gap-v1"
STAGES = ("price_check", "remainder")
ACTION_PROTOCOL = "p_panel_json_actions_v1"
_SLOTS = {"price_check": 80, "remainder": 1520}


def stage_units(stage: str) -> list[str]:
    if stage not in STAGES:
        raise ValueError("unknown P-panel stage")
    checked = bank.price_check_units()
    if stage == "price_check":
        return checked
    chosen = set(checked)
    return [unit for unit in bank.units() if unit not in chosen]


@lru_cache(maxsize=4)
def _plan(stage: str):
    units = stage_units(stage)
    models = campaign.MODELS
    manifest = {
        "schema": SCHEMA,
        "experiment": EXPERIMENT,
        "stage": stage,
        "mode": "live",
        "use": "evaluation_only",
        "split": "component_gap_read",
        "terms_sha256": POOL_TERMS_HASH,
        "payment_rule": POOL_PAYMENT_RULE,
        "reward_rate_bps": 13000,
        "harness_commit": bank.HARNESS_COMMIT,
        "cases_sha256": bank.CASES_SHA256,
        "engine_sha256": bank.ENGINE_SHA256,
        "settings": {"action_protocol": ACTION_PROTOCOL, "max_turns": bank.MAX_TURNS,
                     "max_output_tokens": campaign.MAX_OUTPUT_TOKENS,
                     "seconds_per_unit": campaign.SECONDS_PER_UNIT,
                     "provider_temperature": "provider_default", "provider_reasoning": "provider_default"},
        "arms": [{"model": model, "revision": route.REVISIONS[model], "route": campaign.ROUTES[model],
                  "repeats": 1, "budget_microusd": campaign.CAPS_MICROUSD[model]} for model in models],
        "cases": [dict(bank.case(unit)) for unit in units],
    }
    blob = json.dumps(manifest, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                      allow_nan=False).encode()
    batch = "pool-" + sha256(blob).hexdigest()
    slots = [[batch, index * len(models) + arm, bank.scenario_id(unit), model, 1, campaign.CAPS_MICROUSD[model]]
             for index, unit in enumerate(units) for arm, model in enumerate(models)]
    pair = sum(campaign.CAPS_MICROUSD.values())
    if (len(slots) != _SLOTS[stage] or sum(slot[-1] for slot in slots[:2]) > pair
            or sum(slot[-1] for slot in slots) > pair * len(units)):
        raise ValueError("P-panel plan exceeds the authorized scope")
    return manifest, batch, slots


def plan(stage: str = "price_check"):
    manifest, batch, slots = _plan(stage)
    return json.loads(json.dumps(manifest)), batch, [list(slot) for slot in slots]


def batch_id(stage: str = "price_check") -> str:
    return _plan(stage)[1]


def load(raw):
    from lab_arena.collection_experiment import Experiment
    from lab_arena.collection_judge import BatchPolicy
    stage = raw.get("stage") if isinstance(raw, dict) else None
    if stage not in STAGES:
        raise ValueError("P-panel offer names no known stage")
    manifest, batch, _ = plan(stage)
    if raw != manifest:
        raise ValueError("P-panel offer differs from the frozen experiment")
    identity = batch.removeprefix("pool-")
    slots = tuple((case, arm, 1) for case in raw["cases"] for arm in raw["arms"])
    return Experiment(raw, "sha256:" + identity, batch, dict(campaign.ROUTES), slots,
                      BatchPolicy(batch, identity, bank.CASES_SHA256))


__all__ = ["ACTION_PROTOCOL", "EXPERIMENT", "SCHEMA", "STAGES", "batch_id", "load", "plan", "stage_units"]
