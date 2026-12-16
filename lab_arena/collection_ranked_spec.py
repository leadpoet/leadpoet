"""Identity and finite slots for the December 4 evaluation-only campaign."""
from dataclasses import asdict
from functools import lru_cache
from hashlib import sha256
import json

from lab_arena.collection_pool import POOL_PAYMENT_RULE, POOL_TERMS_HASH
from lab_arena import ranked_campaign as route
from lab_arena import ranked_cases as bank
from lab_arena import ranked_checks


SCHEMA = "collection.ranked-prospecting-evaluation.v1"
PUBLIC_ACTION_POLICY = "grade_public_actions_v2"
GATE0_COHORT = "gate0_mini_sol_v5"
LEGACY_GATE0_COHORTS = ("gate0_mini_sol_v1", "gate0_mini_sol_v2", "gate0_mini_sol_v3", "gate0_mini_sol_v4")
SOL_SONNET_COHORT = "frontier_sol_sonnet_v1"
OPEN27B_COHORT = "open27b_qwen_deepseek_v1"
QWEN_SOL_COHORT = "qwen_sol_v1"
MINI_QWEN_COHORT = "mini_qwen_v5"
LEGACY_MINI_QWEN_COHORTS = ("mini_qwen_v1", "mini_qwen_v2", "mini_qwen_v3", "mini_qwen_v4")
KIMI_FLASH_COHORT = "kimi_flash_v3"
LEGACY_KIMI_FLASH_COHORTS = ("kimi_flash_v1", "kimi_flash_v2")
SMALL_NEMOTRON_COHORT = "small_nemotron_v3"
SMALL_NEMOTRON_RECOVERY_COHORT = "small_nemotron_v4"
SONNET_KIMI_RECOVERY_V1_COHORT = "ranked_sonnet_kimi_recovery_v1"
SONNET_KIMI_RECOVERY_COHORT = "ranked_sonnet_kimi_recovery_v2"
LEGACY_SMALL_NEMOTRON_COHORTS = ("small_nemotron_v1", "small_nemotron_v2")
MINI_LUNA_COHORT = "mini_luna_v1"
SUBMIT_CHECKS_COHORT = "mini_submit_checks_v3"
LEGACY_SUBMIT_CHECKS_COHORTS = ("mini_submit_checks_v1", "mini_submit_checks_v2")
QWEN_SUBMIT_CHECKS_COHORT = "qwen_submit_checks_v1"
STRICT_SCHEMA_COHORTS = (
    GATE0_COHORT,
    "gate0_mini_sol_v3",
    "gate0_mini_sol_v4",
    SOL_SONNET_COHORT,
    OPEN27B_COHORT,
    QWEN_SOL_COHORT,
    MINI_QWEN_COHORT,
    *LEGACY_MINI_QWEN_COHORTS,
    KIMI_FLASH_COHORT,
    *LEGACY_KIMI_FLASH_COHORTS,
    SMALL_NEMOTRON_COHORT,
    SMALL_NEMOTRON_RECOVERY_COHORT,
    SONNET_KIMI_RECOVERY_V1_COHORT,
    SONNET_KIMI_RECOVERY_COHORT,
    *LEGACY_SMALL_NEMOTRON_COHORTS,
    MINI_LUNA_COHORT,
    SUBMIT_CHECKS_COHORT,
    *LEGACY_SUBMIT_CHECKS_COHORTS,
    QWEN_SUBMIT_CHECKS_COHORT,
)
EXTENDED_OUTPUT_COHORTS = (
    GATE0_COHORT,
    "gate0_mini_sol_v4",
    OPEN27B_COHORT,
    QWEN_SOL_COHORT,
    MINI_QWEN_COHORT,
    *LEGACY_MINI_QWEN_COHORTS,
    KIMI_FLASH_COHORT,
    *LEGACY_KIMI_FLASH_COHORTS,
    SMALL_NEMOTRON_COHORT,
    SMALL_NEMOTRON_RECOVERY_COHORT,
    SONNET_KIMI_RECOVERY_V1_COHORT,
    SONNET_KIMI_RECOVERY_COHORT,
    *LEGACY_SMALL_NEMOTRON_COHORTS,
    MINI_LUNA_COHORT,
    SUBMIT_CHECKS_COHORT,
    QWEN_SUBMIT_CHECKS_COHORT,
)
LONG_EPISODE_COHORTS = (
    MINI_QWEN_COHORT,
    SMALL_NEMOTRON_RECOVERY_COHORT,
    SONNET_KIMI_RECOVERY_V1_COHORT,
    SONNET_KIMI_RECOVERY_COHORT,
    QWEN_SUBMIT_CHECKS_COHORT,
)
EXTENDED_EPISODE_COHORTS = (
    "mini_qwen_v2",
    "mini_qwen_v3",
    "mini_qwen_v4",
    KIMI_FLASH_COHORT,
    *LEGACY_KIMI_FLASH_COHORTS,
    SMALL_NEMOTRON_COHORT,
    *LEGACY_SMALL_NEMOTRON_COHORTS,
    MINI_LUNA_COHORT,
    SUBMIT_CHECKS_COHORT,
)


def plan(*, public_actions=False, bounded_actions=False, gate0=False, sol_sonnet=False, open27b=False,
         qwen_sol=False, mini_qwen=False, kimi_flash=False, small_nemotron=False, mini_luna=False,
         cohort=None, submit_checks=False, qwen_submit_checks=False,
         small_nemotron_recovery=False, sonnet_kimi_recovery=False):
    if sum(map(bool, (public_actions, bounded_actions, gate0, sol_sonnet,
                      open27b, qwen_sol, mini_qwen, kimi_flash,
                      small_nemotron, small_nemotron_recovery, sonnet_kimi_recovery, mini_luna, submit_checks,
                      qwen_submit_checks))) > 1:
        raise ValueError("ranked campaign modes are mutually exclusive")
    sol_sonnet_mode = sol_sonnet
    kimi_flash_mode = kimi_flash
    small_nemotron_mode = small_nemotron or small_nemotron_recovery
    if cohort is not None:
        if gate0 and cohort not in (GATE0_COHORT, *LEGACY_GATE0_COHORTS):
            raise ValueError("unknown gate0 ranked cohort")
        if sol_sonnet and cohort != SOL_SONNET_COHORT:
            raise ValueError("unknown sol_sonnet ranked cohort")
        if open27b and cohort != OPEN27B_COHORT:
            raise ValueError("unknown open27b ranked cohort")
        if qwen_sol and cohort != QWEN_SOL_COHORT:
            raise ValueError("unknown qwen_sol ranked cohort")
        if mini_qwen and cohort not in (MINI_QWEN_COHORT, *LEGACY_MINI_QWEN_COHORTS):
            raise ValueError("unknown mini_qwen ranked cohort")
        if kimi_flash and cohort not in (KIMI_FLASH_COHORT, *LEGACY_KIMI_FLASH_COHORTS):
            raise ValueError("unknown kimi_flash ranked cohort")
        if small_nemotron and cohort not in (SMALL_NEMOTRON_COHORT, *LEGACY_SMALL_NEMOTRON_COHORTS):
            raise ValueError("unknown small_nemotron ranked cohort")
        if small_nemotron_recovery and cohort != SMALL_NEMOTRON_RECOVERY_COHORT:
            raise ValueError("unknown small_nemotron recovery ranked cohort")
        if sonnet_kimi_recovery and cohort not in (SONNET_KIMI_RECOVERY_V1_COHORT, SONNET_KIMI_RECOVERY_COHORT):
            raise ValueError("unknown Sonnet + Kimi recovery ranked cohort")
        if mini_luna and cohort != MINI_LUNA_COHORT:
            raise ValueError("unknown mini_luna ranked cohort")
        if submit_checks and cohort not in (SUBMIT_CHECKS_COHORT, *LEGACY_SUBMIT_CHECKS_COHORTS):
            raise ValueError("unknown submit_checks ranked cohort")
        if qwen_submit_checks and cohort != QWEN_SUBMIT_CHECKS_COHORT:
            raise ValueError("unknown qwen_submit_checks ranked cohort")
        if not (gate0 or sol_sonnet_mode or open27b or qwen_sol or mini_qwen or kimi_flash_mode or small_nemotron_mode or sonnet_kimi_recovery or mini_luna or submit_checks or qwen_submit_checks):
            raise ValueError(
                "cohort requires gate0, sol_sonnet, open27b, qwen_sol, mini_qwen, kimi_flash, small_nemotron, mini_luna, submit_checks, or qwen_submit_checks"
            )
    if gate0:
        effective_cohort = GATE0_COHORT if cohort is None else cohort
    elif sonnet_kimi_recovery:
        effective_cohort = SONNET_KIMI_RECOVERY_COHORT if cohort is None else cohort
    elif sol_sonnet_mode:
        effective_cohort = SOL_SONNET_COHORT
    elif open27b:
        effective_cohort = OPEN27B_COHORT
    elif qwen_sol:
        effective_cohort = QWEN_SOL_COHORT
    elif mini_qwen:
        effective_cohort = MINI_QWEN_COHORT if cohort is None else cohort
    elif kimi_flash_mode:
        effective_cohort = KIMI_FLASH_COHORT if cohort is None else cohort
    elif small_nemotron_mode:
        effective_cohort = (SMALL_NEMOTRON_RECOVERY_COHORT if small_nemotron_recovery else SMALL_NEMOTRON_COHORT)
        if cohort is not None:
            effective_cohort = cohort
    elif mini_luna:
        effective_cohort = MINI_LUNA_COHORT
    elif submit_checks:
        effective_cohort = SUBMIT_CHECKS_COHORT if cohort is None else cohort
    elif qwen_submit_checks:
        effective_cohort = QWEN_SUBMIT_CHECKS_COHORT
    else:
        effective_cohort = None
    strict_schema = effective_cohort in STRICT_SCHEMA_COHORTS
    sonnet_kimi_recovery_v1 = effective_cohort == SONNET_KIMI_RECOVERY_V1_COHORT
    models = (
        route.GATE0_MODELS
        if gate0
        else (
            route.RANKED_SONNET_KIMI_RECOVERY_MODELS
            if sonnet_kimi_recovery
            else (
            route.RANKED_SOL_SONNET_MODELS
            if sol_sonnet_mode
            else (
                route.RANKED_OPEN27B_MODELS
                if open27b
                else (
                    route.RANKED_QWEN_SOL_MODELS
                    if qwen_sol
                    else (
                        route.RANKED_MINI_QWEN_MODELS
                        if mini_qwen
                        else (
                            route.RANKED_KIMI_FLASH_MODELS
                            if kimi_flash_mode
                            else (
                                route.RANKED_SMALL_NEMOTRON_MODELS
                                if small_nemotron_mode
                                else (
                                    route.RANKED_MINI_LUNA_MODELS
                                    if mini_luna
                                    else (
                                        route.SUBMIT_CHECKS_MODELS
                                        if submit_checks
                                        else (route.QWEN_SUBMIT_CHECKS_MODELS if qwen_submit_checks else (route.SONNET, route.OPUS))
                                    )
                                )
                            )
                        )
                    )
                )
            ))
        )
    )
    bounded = bounded_actions or gate0 or sol_sonnet_mode or sonnet_kimi_recovery or open27b or qwen_sol or mini_qwen or kimi_flash_mode or small_nemotron_mode or mini_luna or submit_checks or qwen_submit_checks
    cases = bank.cases(bounded)
    schema_sha = bank.STRICT_ACTION_SCHEMA_SHA256 if strict_schema else bank.ACTION_SCHEMA_SHA256
    max_output_tokens = (
        max(route.ranked_max_output_tokens(m) for m in models)
        if effective_cohort in EXTENDED_OUTPUT_COHORTS
        else 4096
    )
    episode_seconds = (
        route.LONG_SECONDS_PER_EPISODE
        if effective_cohort in LONG_EPISODE_COHORTS
        else (route.EXTENDED_SECONDS_PER_EPISODE if effective_cohort in EXTENDED_EPISODE_COHORTS else 300)
    )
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
        "action_schema_sha256": schema_sha,
        "settings": {"requested_leads": 20, "max_turns": 64, "max_output_tokens": max_output_tokens,
                     "seconds_per_campaign": episode_seconds, "provider_temperature": "provider_default"},
        "arms": [{"model": model, "revision": route.REVISIONS[model],
                  "route": (route.RANKED_SONNET_KIMI_RECOVERY_V1_ROUTES[model]
                            if sonnet_kimi_recovery and sonnet_kimi_recovery_v1
                            else route.RANKED_SONNET_KIMI_RECOVERY_V2_ROUTES[model]
                            if sonnet_kimi_recovery else route.ALL_ROUTES[model]), "repeats": 1,
                  "budget_microusd": route.CAPS_MICROUSD[model]} for model in models],
        "cases": [dict(asdict(case), scenario_id=f"RP-s{case.ordinal}") for case in cases],
    }
    if bounded:
        manifest["settings"]["prompt_policy"] = "bounded_actions_v3"
    if public_actions or bounded:
        manifest["settings"]["response_policy"] = PUBLIC_ACTION_POLICY
    if effective_cohort is not None:
        manifest["settings"]["cohort"] = effective_cohort
    if submit_checks or qwen_submit_checks:
        # Untuned model twice on each campaign: slot 2n is the original loop, slot 2n+1 runs behind the checks.
        manifest["arms"][0]["arm"], manifest["arms"][1]["arm"] = "control", "checks"
        manifest["arms"][1]["checks"] = ranked_checks.POLICY
        manifest["settings"]["checks_sha256"] = ranked_checks.source_sha256()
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


@lru_cache(maxsize=32)
def batch_id(public_actions=False, *, bounded_actions=False, gate0=False, sol_sonnet=False, open27b=False,
             qwen_sol=False, mini_qwen=False, kimi_flash=False, small_nemotron=False, mini_luna=False,
             submit_checks=False, qwen_submit_checks=False, small_nemotron_recovery=False,
             sonnet_kimi_recovery=False, cohort=None):
    return plan(
        public_actions=public_actions,
        bounded_actions=bounded_actions,
        gate0=gate0,
        sol_sonnet=sol_sonnet,
        open27b=open27b,
        qwen_sol=qwen_sol,
        mini_qwen=mini_qwen,
        kimi_flash=kimi_flash,
        small_nemotron=small_nemotron,
        mini_luna=mini_luna,
        submit_checks=submit_checks,
        qwen_submit_checks=qwen_submit_checks,
        small_nemotron_recovery=small_nemotron_recovery,
        sonnet_kimi_recovery=sonnet_kimi_recovery,
        cohort=cohort,
    )[1]


def load(raw):
    from lab_arena.collection_experiment import Experiment
    from lab_arena.collection_judge import BatchPolicy
    settings = raw.get("settings")
    cohort = settings.get("cohort") if isinstance(settings, dict) else None
    gate0 = cohort in (GATE0_COHORT, *LEGACY_GATE0_COHORTS)
    sol_sonnet = cohort == SOL_SONNET_COHORT
    sonnet_kimi_recovery = cohort in (SONNET_KIMI_RECOVERY_V1_COHORT, SONNET_KIMI_RECOVERY_COHORT)
    open27b = cohort == OPEN27B_COHORT
    qwen_sol = cohort == QWEN_SOL_COHORT
    mini_qwen = cohort in (MINI_QWEN_COHORT, *LEGACY_MINI_QWEN_COHORTS)
    kimi_flash = cohort in (KIMI_FLASH_COHORT, *LEGACY_KIMI_FLASH_COHORTS)
    small_nemotron = cohort in (SMALL_NEMOTRON_COHORT, *LEGACY_SMALL_NEMOTRON_COHORTS)
    small_nemotron_recovery = cohort == SMALL_NEMOTRON_RECOVERY_COHORT
    mini_luna = cohort == MINI_LUNA_COHORT
    submit_checks = cohort in (SUBMIT_CHECKS_COHORT, *LEGACY_SUBMIT_CHECKS_COHORTS)
    qwen_submit_checks = cohort == QWEN_SUBMIT_CHECKS_COHORT
    fixed = (gate0 or sol_sonnet or sonnet_kimi_recovery or open27b or qwen_sol or mini_qwen or kimi_flash
             or small_nemotron or small_nemotron_recovery or mini_luna or submit_checks or qwen_submit_checks)
    bounded = not fixed and isinstance(settings, dict) and settings.get("prompt_policy") == "bounded_actions_v3"
    # plan(bounded_actions=True) also writes the public response policy, so a bounded
    # offer (the December 5 canary) carries both fields. It is one mode, not two.
    public_actions = (not fixed and not bounded and isinstance(settings, dict)
                      and settings.get("response_policy") == PUBLIC_ACTION_POLICY)
    manifest, batch, _ = plan(
        public_actions=public_actions,
        bounded_actions=bounded,
        gate0=gate0,
        sol_sonnet=sol_sonnet,
        open27b=open27b,
        qwen_sol=qwen_sol,
        mini_qwen=mini_qwen,
        kimi_flash=kimi_flash,
        small_nemotron=small_nemotron,
        mini_luna=mini_luna,
        cohort=cohort if fixed else None,
        submit_checks=submit_checks,
        qwen_submit_checks=qwen_submit_checks,
        small_nemotron_recovery=small_nemotron_recovery,
        sonnet_kimi_recovery=sonnet_kimi_recovery,
    )
    if raw != manifest:
        raise ValueError("ranked offer differs from the frozen experiment")
    identity = batch.removeprefix("pool-")
    slots = tuple((case, arm, 1) for case in raw["cases"] for arm in raw["arms"])
    routes = (
        route.GATE0_ROUTES
        if gate0
        else (
            (route.RANKED_SONNET_KIMI_RECOVERY_V1_ROUTES
             if cohort == SONNET_KIMI_RECOVERY_V1_COHORT
             else route.RANKED_SONNET_KIMI_RECOVERY_V2_ROUTES
             if sonnet_kimi_recovery else route.RANKED_SOL_SONNET_ROUTES)
            if sol_sonnet or sonnet_kimi_recovery
            else (
                route.RANKED_OPEN27B_ROUTES
                if open27b
                else (
                    route.RANKED_QWEN_SOL_ROUTES
                    if qwen_sol
                    else (
                        route.RANKED_MINI_QWEN_ROUTES
                        if mini_qwen
                        else (
                            route.RANKED_KIMI_FLASH_ROUTES
                            if kimi_flash
                            else (
                                route.RANKED_SMALL_NEMOTRON_ROUTES
                                if small_nemotron or small_nemotron_recovery
                                else (
                                    route.RANKED_MINI_LUNA_ROUTES
                                    if mini_luna
                                    else (
                                        route.SUBMIT_CHECKS_ROUTES
                                        if submit_checks
                                        else (route.QWEN_SUBMIT_CHECKS_ROUTES if qwen_submit_checks else route.ROUTES)
                                    )
                                )
                            )
                        )
                    )
                )
            )
        )
    )
    return Experiment(raw, "sha256:" + identity, batch, dict(routes), slots,
                      BatchPolicy(batch, identity, raw["action_schema_sha256"]))
