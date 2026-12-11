"""Identity and finite slots for the P-panel component gap read: Sonnet against untuned Mini.

Two stages, as Poet-26B `docs/component-gap-read.md` froze them: the 40-unit price check (ten
units per panel) and the 760 remaining units. Each unit runs once on each arm; slot 2n is Sonnet
and slot 2n+1 is Mini on the same unit, so canary slots 0 and 1 are one matched pair.

The open-teacher ceiling read (owner approval of 2026-12-11) runs the six open teachers once on
each of the same units, with the same settings, to measure their ceiling on the panels. It is
three more two-arm rosters per gap-read stage (`TEACHER_STAGES`), each with its own batch, so the
gap read's manifests and batch IDs are untouched. A stage here is only a frozen plan: the database
runs a batch only after a migration registers its roster and approves its receipts.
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
TEACHER_EXPERIMENT = "prospecting-open-teacher-ceiling-v1"
# `<pair>_price_check` runs the gap read's 40 price-check units and `<pair>_remainder` its other 760.
TEACHER_STAGES = tuple(f"{pair}_{stage}" for stage in STAGES for pair in campaign.TEACHER_PAIRS)
ALL_STAGES = STAGES + TEACHER_STAGES
ACTION_PROTOCOL = "p_panel_json_actions_v1"
_SLOTS = {"price_check": 80, "remainder": 1520}
# RESEARCH LAB, 2026-12-11, within the 60 USD Gavin approved for the read: every slot of an
# open-teacher price check after its canary pair (slots 2 to 79) may spend at most 0.15 USD of
# provider charges, about 5x the largest settled canary. The batch keeps its manifest, batch ID and
# per-model caps, so the canary pair keeps its ranked caps and digests. The database enforces the
# same per-slot cap (`arena_ops.slot_cap_override_v1`, migration 931).
CAPPED_STAGES = tuple(f"{pair}_price_check" for pair in campaign.TEACHER_PAIRS)
CAPPED_SLOT_MICROUSD = 150_000


def slot_cap(stage: str, slot: int, model: str) -> int:
    """A slot's spend cap: the model's ranked cap, or the capped price-check remainder's 0.15 USD."""
    if stage in CAPPED_STAGES and type(slot) is int and 2 <= slot < _SLOTS["price_check"]:
        return CAPPED_SLOT_MICROUSD
    return campaign.ROSTER_CAPS_MICROUSD[model]


def stage_arms(stage: str):
    """A stage's experiment, split, the gap-read stage whose units it runs, and its two models."""
    if stage in STAGES:
        return EXPERIMENT, "component_gap_read", stage, campaign.MODELS
    for pair, models in campaign.TEACHER_PAIRS.items():
        for units_of in STAGES:
            if stage == f"{pair}_{units_of}":
                return TEACHER_EXPERIMENT, "open_teacher_ceiling_read", units_of, models
    raise ValueError("unknown P-panel stage")


def stage_models(stage: str) -> tuple[str, str]:
    return stage_arms(stage)[3]


def stage_units(stage: str) -> list[str]:
    units_of = stage_arms(stage)[2]
    checked = bank.price_check_units()
    if units_of == "price_check":
        return checked
    chosen = set(checked)
    return [unit for unit in bank.units() if unit not in chosen]


@lru_cache(maxsize=len(ALL_STAGES))
def _plan(stage: str):
    experiment, split, units_of, models = stage_arms(stage)
    units = stage_units(stage)
    routes, caps = campaign.ROSTER_ROUTES, campaign.ROSTER_CAPS_MICROUSD
    manifest = {
        "schema": SCHEMA,
        "experiment": experiment,
        "stage": stage,
        "mode": "live",
        "use": "evaluation_only",
        "split": split,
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
        "arms": [{"model": model, "revision": route.REVISIONS[model], "route": routes[model],
                  "repeats": 1, "budget_microusd": caps[model]} for model in models],
        "cases": [dict(bank.case(unit)) for unit in units],
    }
    blob = json.dumps(manifest, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                      allow_nan=False).encode()
    batch = "pool-" + sha256(blob).hexdigest()
    slots = [[batch, index * len(models) + arm, bank.scenario_id(unit), model, 1,
              slot_cap(stage, index * len(models) + arm, model)]
             for index, unit in enumerate(units) for arm, model in enumerate(models)]
    pair = sum(caps[model] for model in models)
    if (len(models) != 2 or len(slots) != _SLOTS[units_of] or sum(slot[-1] for slot in slots[:2]) > pair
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
    if stage not in ALL_STAGES:
        raise ValueError("P-panel offer names no known stage")
    manifest, batch, _ = plan(stage)
    if raw != manifest:
        raise ValueError("P-panel offer differs from the frozen experiment")
    identity = batch.removeprefix("pool-")
    slots = tuple((case, arm, 1) for case in raw["cases"] for arm in raw["arms"])
    return Experiment(raw, "sha256:" + identity, batch,
                      {model: campaign.ROSTER_ROUTES[model] for model in stage_models(stage)}, slots,
                      BatchPolicy(batch, identity, bank.CASES_SHA256))


__all__ = ["ACTION_PROTOCOL", "ALL_STAGES", "EXPERIMENT", "SCHEMA", "STAGES", "TEACHER_EXPERIMENT",
           "TEACHER_STAGES", "CAPPED_SLOT_MICROUSD", "CAPPED_STAGES", "batch_id", "load", "plan", "slot_cap",
           "stage_arms", "stage_models", "stage_units"]
