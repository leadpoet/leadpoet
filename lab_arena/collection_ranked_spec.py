"""Identity and finite slots for the December 4 evaluation-only campaign."""
from dataclasses import asdict
from functools import lru_cache
from hashlib import sha256
import json

from lab_arena.collection_pool import POOL_PAYMENT_RULE, POOL_TERMS_HASH
from lab_arena import ranked_campaign as route
from lab_arena import ranked_cases as bank


SCHEMA = "collection.ranked-prospecting-evaluation.v1"
PUBLIC_ACTION_POLICY = "grade_public_actions_v2"
GATE0_COHORT = "gate0_mini_sol_v2"
LEGACY_GATE0_COHORTS = ("gate0_mini_sol_v1",)


def plan(*, public_actions=False, bounded_actions=False, gate0=False, cohort=None):
    if gate0 and (public_actions or bounded_actions):
        raise ValueError("gate0 already selects bounded public actions")
    if cohort is not None and (not gate0 or cohort not in (GATE0_COHORT, *LEGACY_GATE0_COHORTS)):
        raise ValueError("unknown gate0 ranked cohort")
    models = route.GATE0_MODELS if gate0 else (route.SONNET, route.OPUS)
    bounded = bounded_actions or gate0
    cases = bank.cases(bounded)
    manifest = {
        "schema": SCHEMA,
        "mode": "live",
        "use": "evaluation_only",
        "split": "development",
        "terms_sha256": POOL_TERMS_HASH,
        "payment_rule": POOL_PAYMENT_RULE,
        "reward_rate_bps": 13000,
        "source_manifest_sha256": bank.MANIFEST_SHA256,
        "runner_sha256": bank.RUNNER_SHA256,
        "harness_commit": bank.HARNESS_COMMIT,
        "action_schema_sha256": bank.ACTION_SCHEMA_SHA256,
        "settings": {"requested_leads": 20, "max_turns": 64, "max_output_tokens": 4096,
                     "seconds_per_campaign": 300, "provider_temperature": "provider_default"},
        "arms": [{"model": model, "revision": route.REVISIONS[model], "route": route.ALL_ROUTES[model], "repeats": 1,
                  "budget_microusd": route.CAPS_MICROUSD[model]} for model in models],
        "cases": [dict(asdict(case), scenario_id=f"RP-s{case.ordinal}") for case in cases],
    }
    if bounded:
        manifest["settings"]["prompt_policy"] = "bounded_actions_v3"
    if public_actions or bounded:
        manifest["settings"]["response_policy"] = PUBLIC_ACTION_POLICY
    if gate0:
        manifest["settings"]["cohort"] = GATE0_COHORT if cohort is None else cohort
    blob = json.dumps(manifest, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                      allow_nan=False).encode()
    batch_id = "pool-" + sha256(blob).hexdigest()
    slots = [[batch_id, index * len(models) + arm, f"RP-s{case.ordinal}", model, 1,
              route.CAPS_MICROUSD[model]]
             for index, case in enumerate(cases) for arm, model in enumerate(models)]
    if (len(slots) != 72 or sum(slot[-1] for slot in slots[:2]) > 12_000_000
            or sum(slot[-1] for slot in slots) > 420_000_000):
        raise ValueError("ranked campaign plan exceeds the authorized scope")
    return manifest, batch_id, slots


@lru_cache(maxsize=8)
def batch_id(public_actions=False, *, bounded_actions=False, gate0=False):
    return plan(public_actions=public_actions, bounded_actions=bounded_actions, gate0=gate0)[1]


def load(raw):
    from lab_arena.collection_experiment import Experiment
    from lab_arena.collection_judge import BatchPolicy
    settings = raw.get("settings")
    cohort = settings.get("cohort") if isinstance(settings, dict) else None
    gate0 = cohort in (GATE0_COHORT, *LEGACY_GATE0_COHORTS)
    public_actions = not gate0 and isinstance(settings, dict) and settings.get("response_policy") == PUBLIC_ACTION_POLICY
    bounded = not gate0 and isinstance(settings, dict) and settings.get("prompt_policy") == "bounded_actions_v3"
    manifest, batch, _ = plan(public_actions=public_actions, bounded_actions=bounded, gate0=gate0,
                              cohort=cohort if gate0 else None)
    if raw != manifest:
        raise ValueError("ranked offer differs from the frozen experiment")
    identity = batch.removeprefix("pool-")
    slots = tuple((case, arm, 1) for case in raw["cases"] for arm in raw["arms"])
    routes = route.GATE0_ROUTES if gate0 else route.ROUTES
    return Experiment(raw, "sha256:" + identity, batch, dict(routes), slots,
                      BatchPolicy(batch, identity, bank.ACTION_SCHEMA_SHA256))
