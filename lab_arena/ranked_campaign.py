"""Pinned OpenRouter routes and wire format for the matched December 4 evaluations."""
from decimal import Decimal, InvalidOperation
from hashlib import sha256
from lab_arena import contracts, ranked_cases


SONNET = "anthropic/claude-sonnet-5.5"
OPUS = "anthropic/claude-opus-5.5"
MINI = "thinkingmachines/inkling-2-mini"
SOL = "openai/gpt-6.2-sol"
QWEN27B = "qwen/qwen3.8-27b"
DEEPSEEK_V4_PRO = "deepseek/deepseek-v4-pro-0813"
KIMI_K31_PRO = "moonshotai/kimi-k3.1-pro"
MISTRAL_LARGE_4 = "mistralai/mistral-large-4-0"
NEMOTRON_SUPER = "nvidia/nemotron-3.5-super-vl"
DEEPSEEK_V41_FLASH = "deepseek/deepseek-v4.1-flash-1017"
# Released December 14 (MIT). Only dedicated P-panel and hashed scorecard rosters can use this model. Keep it out of
# ALL_ROUTES: every route map that equals ALL_ROUTES keeps its exact keys.
DEEPSEEK_V41_FLASH_1214 = "deepseek/deepseek-v4.1-flash-1214"
INKLING_SMALL = "thinkingmachines/inkling-2-small"
INTELLECT_4 = "prime-intellect/intellect-4"
MUSE_GLIMMER = "meta/muse-glimmer-1.5"
MISTRAL_5_FLASH = "mistralai/mistral-5-flash"
ASTRA = "openai/gpt-6.3-astra"
ASTRA_LONG_CONTEXT = 272_000
MISTRAL_5_NANO = "mistralai/mistral-5-nano"
TERRA_61 = "openai/gpt-6.1-terra"
GLM_52 = "z-ai/glm-5.2"
# The open-serving contact-P9 screen (Poet card open-serving-p9-screen-2026-12-16) runs these two only on
# their own P-panel rosters (P_PANEL_SERVING_ROUTES), so they are not in ALL_ROUTES either.
GLM_54 = "z-ai/glm-5.4"
MINIMAX_M3 = "minimax/minimax-m3"
# GLM 5.3 Flash (Poet-26B card glm-contact-headroom, Poet PR 1226) runs only on its own contact-P9 and contact-P10
# rosters (P_PANEL_GLM53_FLASH_ROUTES), so it is not in ALL_ROUTES either.
GLM_53_FLASH = "z-ai/glm-5.3-flash"
LUNA = "openai/gpt-6-luna"
# Sales 1000 only (Poet card sales-1000-qwen4-2026-12-25), so it is not in ALL_ROUTES.
QWEN4_35B = "qwen/qwen4-35b-a3b"
# No provider lists zero retention for these two. They run only in their own Sales 1000 batches
# (SALES_RETAINED_ROUTES), so provider_policy, which always demands it, has no route for them.
OPUS_56 = "anthropic/claude-opus-5.6"
FABLE = "anthropic/claude-fable-5.2"
SALES_RETAINED_ROUTES = ({OPUS_56: "google-vertex/global"}, {FABLE: "google-vertex/global"})
# Only the hashed skill requests use these. Preserve every prior campaign's route map.
HAIKU = "anthropic/claude-haiku-5.5"
SOL_6 = "openai/gpt-6-sol"
SKILL_ROUTES = {HAIKU: "google-vertex/global", SOL_6: "azure"}
MODELS = (SONNET, OPUS)
GATE0_MODELS = (MINI, SOL)
RANKED_SOL_SONNET_MODELS = (SOL, SONNET)
RANKED_OPEN27B_MODELS = (QWEN27B, DEEPSEEK_V4_PRO)
RANKED_QWEN_SOL_MODELS = (QWEN27B, SOL)
RANKED_MINI_QWEN_MODELS = (MINI, QWEN27B)
RANKED_KIMI_FLASH_MODELS = (KIMI_K31_PRO, DEEPSEEK_V41_FLASH)
RANKED_SMALL_NEMOTRON_MODELS = (INKLING_SMALL, NEMOTRON_SUPER)
RANKED_SONNET_KIMI_RECOVERY_MODELS = (KIMI_K31_PRO, SONNET)
RANKED_MINI_LUNA_MODELS = (MINI, LUNA)
QWEN_SUBMIT_CHECKS_MODELS = (QWEN27B, QWEN27B)
ICP_FRONTIER_MODELS = (SOL, SONNET)
ICP_OPEN_QWEN_KIMI_MODELS = (QWEN27B, KIMI_K31_PRO)
ICP_SMALL_FLASH_MODELS = (INKLING_SMALL, DEEPSEEK_V41_FLASH)
ICP_MINI_LUNA_MODELS = (MINI, LUNA)
GTM_SONNET_MODELS = (MINI, SONNET)
GTM_SOL_SONNET_MODELS = (SOL, SONNET)
GTM_OPUS_SOL_MODELS = (SOL, OPUS)
GTM_OPEN27B_MODELS = (QWEN27B, DEEPSEEK_V4_PRO)
GTM_KIMI_MISTRAL_MODELS = (KIMI_K31_PRO, MISTRAL_LARGE_4)
GTM_NEMOTRON_FLASH_MODELS = (NEMOTRON_SUPER, DEEPSEEK_V41_FLASH)
GTM_SMALL_MINI_MODELS = (INKLING_SMALL, MINI)
GTM_MINI_LUNA_MODELS = (MINI, LUNA)
ROUTES = dict.fromkeys(MODELS, "google-vertex/global")
ALL_ROUTES = {
    **ROUTES,
    MINI: "primeintellect/flex",
    SOL: "azure",
    QWEN27B: "deepinfra/fp8",
    DEEPSEEK_V4_PRO: "deepinfra/fp8",
    KIMI_K31_PRO: "deepinfra/bf16",
    MISTRAL_LARGE_4: "mistral/zdr",
    NEMOTRON_SUPER: "deepinfra/fp4",
    DEEPSEEK_V41_FLASH: "particle-ai/us/flex",
    INKLING_SMALL: "deepinfra/fp4",
    LUNA: "azure",
}
GATE0_ROUTES = {model: ALL_ROUTES[model] for model in GATE0_MODELS}
RANKED_SOL_SONNET_ROUTES = {model: ALL_ROUTES[model] for model in RANKED_SOL_SONNET_MODELS}
RANKED_OPEN27B_ROUTES = {model: ALL_ROUTES[model] for model in RANKED_OPEN27B_MODELS}
RANKED_QWEN_SOL_ROUTES = {model: ALL_ROUTES[model] for model in RANKED_QWEN_SOL_MODELS}
RANKED_MINI_QWEN_ROUTES = {model: ALL_ROUTES[model] for model in RANKED_MINI_QWEN_MODELS}
RANKED_KIMI_FLASH_ROUTES = {model: ALL_ROUTES[model] for model in RANKED_KIMI_FLASH_MODELS}
RANKED_SMALL_NEMOTRON_ROUTES = {model: ALL_ROUTES[model] for model in RANKED_SMALL_NEMOTRON_MODELS}
RANKED_SONNET_KIMI_RECOVERY_ROUTES = {model: ALL_ROUTES[model] for model in RANKED_SONNET_KIMI_RECOVERY_MODELS}
# v1 remains frozen for replay. v2 uses Fireworks for Kimi because the
# previous DeepInfra lane rate-limited even when serialized.
RANKED_SONNET_KIMI_RECOVERY_V1_ROUTES = RANKED_SONNET_KIMI_RECOVERY_ROUTES
RANKED_SONNET_KIMI_RECOVERY_V2_ROUTES = {
    **RANKED_SONNET_KIMI_RECOVERY_ROUTES,
    KIMI_K31_PRO: "fireworks",
}
# Additional, explicitly versioned provider trials. Each map is immutable once
# its batch is registered, so a later throttle does not rewrite earlier bills.
RANKED_SONNET_KIMI_RECOVERY_V3_ROUTES = {
    **RANKED_SONNET_KIMI_RECOVERY_ROUTES,
    KIMI_K31_PRO: "inference-net/mxfp4",
}
RANKED_SONNET_KIMI_RECOVERY_V4_ROUTES = {
    **RANKED_SONNET_KIMI_RECOVERY_ROUTES,
    KIMI_K31_PRO: "nebius/fp4",
}
RANKED_SONNET_KIMI_RECOVERY_ROUTES_BY_COHORT = {
    "ranked_sonnet_kimi_recovery_v1": RANKED_SONNET_KIMI_RECOVERY_V1_ROUTES,
    "ranked_sonnet_kimi_recovery_v2": RANKED_SONNET_KIMI_RECOVERY_V2_ROUTES,
    "ranked_sonnet_kimi_recovery_v3": RANKED_SONNET_KIMI_RECOVERY_V3_ROUTES,
    "ranked_sonnet_kimi_recovery_v4": RANKED_SONNET_KIMI_RECOVERY_V4_ROUTES,
}
RANKED_SONNET_KIMI_RECOVERY_ROUTE_SETS = tuple(RANKED_SONNET_KIMI_RECOVERY_ROUTES_BY_COHORT.values())
RANKED_MINI_LUNA_ROUTES = {model: ALL_ROUTES[model] for model in RANKED_MINI_LUNA_MODELS}
SUBMIT_CHECKS_MODELS = (MINI, MINI)  # the same model twice: the original loop, then the checked one
SUBMIT_CHECKS_ROUTES = {MINI: ALL_ROUTES[MINI]}
QWEN_SUBMIT_CHECKS_ROUTES = {QWEN27B: ALL_ROUTES[QWEN27B]}
ICP_FRONTIER_ROUTES = {model: ALL_ROUTES[model] for model in ICP_FRONTIER_MODELS}
ICP_OPEN_QWEN_KIMI_ROUTES = {model: ALL_ROUTES[model] for model in ICP_OPEN_QWEN_KIMI_MODELS}
ICP_SMALL_FLASH_ROUTES = {model: ALL_ROUTES[model] for model in ICP_SMALL_FLASH_MODELS}
ICP_MINI_LUNA_ROUTES = {model: ALL_ROUTES[model] for model in ICP_MINI_LUNA_MODELS}
GTM_SONNET_ROUTES = {model: ALL_ROUTES[model] for model in GTM_SONNET_MODELS}
GTM_SOL_SONNET_ROUTES = {model: ALL_ROUTES[model] for model in GTM_SOL_SONNET_MODELS}
GTM_OPUS_SOL_ROUTES = {model: ALL_ROUTES[model] for model in GTM_OPUS_SOL_MODELS}
GTM_OPEN27B_ROUTES = {model: ALL_ROUTES[model] for model in GTM_OPEN27B_MODELS}
GTM_KIMI_MISTRAL_ROUTES = {model: ALL_ROUTES[model] for model in GTM_KIMI_MISTRAL_MODELS}
GTM_NEMOTRON_FLASH_ROUTES = {model: ALL_ROUTES[model] for model in GTM_NEMOTRON_FLASH_MODELS}
GTM_SMALL_MINI_ROUTES = {model: ALL_ROUTES[model] for model in GTM_SMALL_MINI_MODELS}
GTM_MINI_LUNA_ROUTES = {model: ALL_ROUTES[model] for model in GTM_MINI_LUNA_MODELS}
# Email RL drafts run one model per roster (lab_arena/collection_email_rl.py).
EMAIL_RL_MODELS = (MINI, KIMI_K31_PRO, MISTRAL_LARGE_4, DEEPSEEK_V41_FLASH, LUNA, SOL)
EMAIL_RL_ROUTE_SETS = tuple({model: ALL_ROUTES[model]} for model in EMAIL_RL_MODELS)
# The P-panel reasoning-off open-teacher pairs (lab_arena/p_panel_campaign.py). Kimi runs on
# baseten/fp8, its standing route since migration 947; the others keep their ALL_ROUTES route.
P_PANEL_OFF_PAIRS = (
    (DEEPSEEK_V4_PRO, KIMI_K31_PRO), (QWEN27B, DEEPSEEK_V41_FLASH), (MISTRAL_LARGE_4, NEMOTRON_SUPER),
)
P_PANEL_OFF_ROUTES = {model: ALL_ROUTES[model] for pair in P_PANEL_OFF_PAIRS for model in pair} | {
    KIMI_K31_PRO: "baseten/fp8"}
P_PANEL_OFF_ROUTE_SETS = tuple({model: P_PANEL_OFF_ROUTES[model] for model in pair} for pair in P_PANEL_OFF_PAIRS)
# The P-panel frontier arm runs Opus on its own rosters. GPT-6.2 Sol runs on three rosters of its
# own (sol_p10, sol_p9, sol_p8): no Sol endpoint passes the lane's strict zero-retention filter, so
# they need an explicit safety-retention allowance. Synthetic email has its own digest-bound approval.
P_PANEL_OPUS_ROUTES = {OPUS: ALL_ROUTES[OPUS]}
P_PANEL_SOL_ROUTES = {SOL: ALL_ROUTES[SOL]}
# Sol's azure route stalled on December 14 (its backoff reached 900 s with 82 selected slots unclaimed), so
# Gavin extended the same allowance to Sol's openai route for these three panels only (December 15): the
# unrun units move to three more Sol rosters on "openai" (sol_openai_p10, sol_openai_p9, sol_openai_p8).
# Every other Sol lane keeps ALL_ROUTES[SOL]; no other model or roster gains a route.
P_PANEL_SOL_OPENAI_ROUTES = {SOL: "openai"}
# The open-teacher read's wave 1, roster A (Poet-26B docs/component-gap-read.md, amended by Poet PR 687):
# DeepSeek V4 Pro alone, reasoning off, on its standing route, one roster per panel.
P_PANEL_PRO_ROUTES = {DEEPSEEK_V4_PRO: ALL_ROUTES[DEEPSEEK_V4_PRO]}
# DeepSeek V4.1 Flash 1214 (Poet PR 688) first ran on Cloudflare (migration 963). Cloudflare kept
# rate-limiting it, so Poet PR 704 moved the arm to parasail/fp8: strict zero retention without safety
# retention, structured output and the reasoning-effort setting, at Cloudflare's price. Its requests now
# name parasail/fp8 only; the Cloudflare rosters keep their frozen route map and are no longer bound.
# parasail/fp8 then returned 429 on the first canary at concurrency 1 (December 14), so the arm moved
# once more, to its backup route crusoe/fp8 (same filter, 0.21/0.876 USD per million tokens), which
# returned 429 too. Poet PR 724 then picks the route by parallel one-unit canaries on four fp8 providers
# with separate rate-limit pools, and Poet PR 725 adds every other strict zero-retention route with
# structured output (fp4 included), in this order; the arm takes the first whose canary is accepted with
# no 429 and passes the reasoning-off check. Each is in the strict zero-retention list without safety
# retention, status 0, with structured output, under the frozen 0.3/1.2 ceiling (December 14).
# tenstorrent/fp8 and inferact-vllm lack structured output and are left out.
P_PANEL_FLASH_1214_CLOUDFLARE_ROUTES = {DEEPSEEK_V41_FLASH_1214: "cloudflare"}
P_PANEL_FLASH_1214_PARASAIL_ROUTES = {DEEPSEEK_V41_FLASH_1214: "parasail/fp8"}
P_PANEL_FLASH_1214_CRUSOE_ROUTES = {DEEPSEEK_V41_FLASH_1214: "crusoe/fp8"}
P_PANEL_FLASH_1214_PICK_ROUTES = tuple(
    {DEEPSEEK_V41_FLASH_1214: tag} for tag in (
        "parasail/fp8", "cohere/fp8", "makora/fp8", "inference-net/fp8/us",  # Poet PR 724
        "featherless/fp8", "inference-net/fp8", "pareto-inference/fp8", "relace/prime", "relace/fp4"))  # Poet PR 725
# The route a Flash 1214 request names by default: the first of Poet PR 724's order. A stage's frozen
# route may be any of the four (p_panel_campaign.live_routes).
P_PANEL_FLASH_1214_ROUTES = P_PANEL_FLASH_1214_PICK_ROUTES[0]
# The open-teacher read's wave 1, roster B (Poet PR 687): Kimi K3.1 Pro alone, reasoning off, on its
# ranked route deepinfra/bf16 (structured output), not on the pair stage's baseten/fp8 (none).
P_PANEL_KIMI_ROUTES = {KIMI_K31_PRO: ALL_ROUTES[KIMI_K31_PRO]}
# The open-serving contact-P9 screen (Poet card open-serving-p9-screen-2026-12-16): four open models at provider-
# default reasoning, one route each, every one in OpenRouter's strict zero-retention list without safety retention,
# status 0, with structured output and token limits (December 16). Kimi K3.1 Pro (deepinfra/bf16) and DeepSeek V4
# Pro (deepinfra/fp8) keep their ranked routes. GLM 5.4 has no eligible fp8-or-better route that publishes its
# precision (baseten/fp8 lacks structured output, z-ai/fp8 is not zero-retention), so it takes primeintellect, whose
# precision is unpublished, ahead of mistral/nvfp4. MiniMax M3 takes parasail/fast (fp8): its other fp8 routes lack
# structured output.
P_PANEL_GLM_ROUTES = {GLM_54: "primeintellect"}
P_PANEL_MINIMAX_ROUTES = {MINIMAX_M3: "parasail/fast"}
# GLM 5.3 Flash (card glm-contact-headroom) takes near-ai/fp8 under the same published-precision rule: it publishes fp8
# and is in the strict zero-retention list without safety retention, status 0, with structured output and token
# limits (December 17). Of the five such fp8 routes (baseten, inceptron, mistral, near-ai, parasail) it lists lowest;
# every other eligible route is fp4/nvfp4 or publishes no precision.
P_PANEL_GLM53_FLASH_ROUTES = {GLM_53_FLASH: "near-ai/fp8"}
P_PANEL_SERVING_ROUTES = {**P_PANEL_GLM_ROUTES, **P_PANEL_MINIMAX_ROUTES, **P_PANEL_GLM53_FLASH_ROUTES}
# GLM 5.3 Flash's near-ai/fp8 canary returned 429 from the provider's shared pool on its first call (December 18), so
# the card's fallback, fixed before any reply: the cheapest strict zero-retention fp8 route with published precision
# among baseten, inceptron, mistral and parasail. inceptron, mistral and parasail tied at 0.15/0.50 (baseten 0.195/0.65);
# mistral allows 131,072 output tokens against 943,718, and inceptron precedes parasail by name. Its own ceiling is in
# ROUTE_PRICE_LIMITS; it runs only on its own named stages.
P_PANEL_GLM53_FLASH_FALLBACK_ROUTES = {GLM_53_FLASH: "inceptron/fp8"}
# Its Sales 1000 batches (Poet card sales-1000-glm-flash-2026-12-25) use the one strict zero-retention route that
# publishes bf16, listed at 0.12/0.40 on December 25. Its P-panel stages keep the two routes above.
SALES_GLM53_FLASH_ROUTES = {GLM_53_FLASH: "hyperbolic/zdr/bf16"}
# Sales 1000 #227 only. These routes are isolated from every standing route map and bound to the approved
# synthetic panel. Terra's short-input requests stay below its 272k public pricing tier.
SALES_227_TERRA_ROUTES = {TERRA_61: "azure"}
SALES_227_GLM52_ROUTES = {GLM_52: "baseten/fp8"}
SALES_227_ROUTES = {**SALES_227_TERRA_ROUTES, **SALES_227_GLM52_ROUTES}
SALES_227_ROUTE_SETS = (SALES_227_TERRA_ROUTES, SALES_227_GLM52_ROUTES)
SALES_227_MAX_INPUT_TOKENS = {TERRA_61: 6_144, GLM_52: 6_144}
SALES_227_MAX_OUTPUT_TOKENS = {TERRA_61: 3_584, GLM_52: 4_096}
SALES_227_CAPS_MICROUSD = {TERRA_61: 27_000, GLM_52: 27_000}
SALES_227_TERRA_CONTEXT_TIER = [{
    "min_prompt_tokens": 272_000, "prompt": "0.000002", "completion": "0.0000075",
    "input_cache_read": "0.0000001", "input_cache_write": "0.0000025",
}]
# DeepSeek V4 Pro's serving canary returned 429 on deepinfra/fp8 at concurrency 1 (December 17), so the arm owner
# re-pilots it on four other fp8 routes, in this order, taking the first whose canary is accepted with no 429. Each is
# in the strict zero-retention list without safety retention, status 0, with structured output and token limits
# (December 17). Their list prices (up to 1.32/3.96) exceed V4 Pro's 1.5/3.0 ceiling, so each carries its own
# ceiling (ROUTE_PRICE_LIMITS), on these routes only; every other V4 Pro lane keeps PRICE_LIMITS.
P_PANEL_PRO_SERVING_PICK_ROUTES = tuple(
    {DEEPSEEK_V4_PRO: tag} for tag in ("nebius/fp8", "coreweave/fp8", "parasail/fp8", "pearl-research/fp8"))
# Every frozen evaluation route map. Pricing and revision pins accept exactly these;
# a roster whose routes are missing here can never be priced, so its lanes stop.
SCORECARD_ROUTES = {**SKILL_ROUTES, **P_PANEL_FLASH_1214_PARASAIL_ROUTES,
                    INKLING_SMALL: ALL_ROUTES[INKLING_SMALL], INTELLECT_4: "primeintellect/mxfp8",
                    MUSE_GLIMMER: "deepinfra/fp4", MISTRAL_5_FLASH: "mistral/zdr",
                    MISTRAL_5_NANO: "mistral/zdr", ASTRA: "openai", **P_PANEL_GLM_ROUTES,
                    QWEN4_35B: "coreweave/bf16"}
SALES_WRITING_QWEN_ROUTE = "coreweave/fp8"
SALES_BASETEN_ROUTES = {KIMI_K31_PRO: "baseten/fp8"}
EVALUATION_ROUTE_SETS = (
    {QWEN27B: SALES_WRITING_QWEN_ROUTE},
    SALES_BASETEN_ROUTES,
    {INTELLECT_4: SCORECARD_ROUTES[INTELLECT_4]},
    {MUSE_GLIMMER: SCORECARD_ROUTES[MUSE_GLIMMER]},
    {MISTRAL_5_FLASH: SCORECARD_ROUTES[MISTRAL_5_FLASH]},
    {ASTRA: SCORECARD_ROUTES[ASTRA]},
    {MISTRAL_5_NANO: SCORECARD_ROUTES[MISTRAL_5_NANO]},
    {QWEN4_35B: SCORECARD_ROUTES[QWEN4_35B]}, SALES_GLM53_FLASH_ROUTES,
    {INKLING_SMALL: ALL_ROUTES[INKLING_SMALL]},
    {SONNET: ALL_ROUTES[SONNET]}, *({m: tag} for m, tag in SKILL_ROUTES.items()),
    ROUTES, GATE0_ROUTES, SUBMIT_CHECKS_ROUTES, QWEN_SUBMIT_CHECKS_ROUTES, RANKED_SOL_SONNET_ROUTES,
    RANKED_OPEN27B_ROUTES, RANKED_QWEN_SOL_ROUTES, RANKED_MINI_QWEN_ROUTES, RANKED_KIMI_FLASH_ROUTES,
    RANKED_SMALL_NEMOTRON_ROUTES, RANKED_MINI_LUNA_ROUTES, ICP_FRONTIER_ROUTES, ICP_OPEN_QWEN_KIMI_ROUTES,
    RANKED_SONNET_KIMI_RECOVERY_ROUTES, RANKED_SONNET_KIMI_RECOVERY_V2_ROUTES,
    *RANKED_SONNET_KIMI_RECOVERY_ROUTE_SETS,
    ICP_SMALL_FLASH_ROUTES, ICP_MINI_LUNA_ROUTES, GTM_SONNET_ROUTES,
    GTM_SOL_SONNET_ROUTES, GTM_OPUS_SOL_ROUTES, GTM_OPEN27B_ROUTES, GTM_KIMI_MISTRAL_ROUTES,
    GTM_NEMOTRON_FLASH_ROUTES, GTM_SMALL_MINI_ROUTES, GTM_MINI_LUNA_ROUTES, *EMAIL_RL_ROUTE_SETS,
    *P_PANEL_OFF_ROUTE_SETS, P_PANEL_OPUS_ROUTES, P_PANEL_SOL_ROUTES, P_PANEL_SOL_OPENAI_ROUTES, P_PANEL_PRO_ROUTES,
    P_PANEL_FLASH_1214_CLOUDFLARE_ROUTES, P_PANEL_FLASH_1214_PARASAIL_ROUTES, P_PANEL_FLASH_1214_CRUSOE_ROUTES,
    *P_PANEL_FLASH_1214_PICK_ROUTES[1:], P_PANEL_KIMI_ROUTES, P_PANEL_GLM_ROUTES, P_PANEL_MINIMAX_ROUTES,
    *P_PANEL_PRO_SERVING_PICK_ROUTES, P_PANEL_GLM53_FLASH_ROUTES, P_PANEL_GLM53_FLASH_FALLBACK_ROUTES,
    *SALES_227_ROUTE_SETS, *SALES_RETAINED_ROUTES, ALL_ROUTES,
)
REVISIONS = {
    SONNET: SONNET + "-20260928",
    OPUS: OPUS + "-20260921",
    MINI: MINI + "-20261120",
    SOL: SOL + "-20261117",
    QWEN27B: "qwen/qwen3.8-27b-20260814",
    DEEPSEEK_V4_PRO: "deepseek/deepseek-v4-pro-20260813",
    KIMI_K31_PRO: "moonshotai/kimi-k3.1-pro-20261023",
    MISTRAL_LARGE_4: "mistralai/mistral-large-4-0-20261006",
    NEMOTRON_SUPER: "nvidia/nemotron-3.5-super-vl-20261015",
    DEEPSEEK_V41_FLASH: "deepseek/deepseek-v4.1-flash-20261017",
    DEEPSEEK_V41_FLASH_1214: "deepseek/deepseek-v4.1-flash-20261214",
    INKLING_SMALL: "thinkingmachines/inkling-2-small-20261107",
    INTELLECT_4: "prime-intellect/intellect-4-20261218",
    MUSE_GLIMMER: "meta/muse-glimmer-1.5-20261218",
    MISTRAL_5_FLASH: "mistralai/mistral-5-flash-20261217",
    ASTRA: "openai/gpt-6.3-astra-20261211",
    MISTRAL_5_NANO: "mistralai/mistral-5-nano-20261217",
    TERRA_61: "openai/gpt-6.1-terra-20261026",
    GLM_52: "z-ai/glm-5.2-20260616",
    LUNA: LUNA + "-20260922",
    OPUS_56: OPUS_56 + "-20261221",
    FABLE: FABLE + "-20261109",
    HAIKU: HAIKU + "-20261007",
    SOL_6: SOL_6 + "-20260922",
    GLM_54: "z-ai/glm-5.4-20261202",
    MINIMAX_M3: "minimax/minimax-m3-20260531",
    GLM_53_FLASH: "z-ai/glm-5.3-flash-20260826",
    QWEN4_35B: "qwen/qwen4-35b-a3b-20261203",
}
CAPS_MICROUSD = {
    SONNET: 3_890_000,
    OPUS: 7_770_000,
    MINI: 150_000,
    SOL: 3_890_000,
    QWEN27B: 1_000_000,
    DEEPSEEK_V4_PRO: 2_000_000,
    KIMI_K31_PRO: 2_500_000,
    MISTRAL_LARGE_4: 1_500_000,
    NEMOTRON_SUPER: 500_000,
    DEEPSEEK_V41_FLASH: 500_000,
    INKLING_SMALL: 500_000,
    LUNA: 500_000,
}
ICP_FRONTIER_CAP_MICROUSD = 15_000
ICP_FRONTIER_MAX_TOKENS = 256
ICP_OPEN_CAP_MICROUSD = 50_000
ICP_OPEN_MAX_TOKENS = 2048
GTM_WORKFLOW_CAP_MICROUSD = 50_000
GTM_WORKFLOW_MAX_TOKENS = 512
GTM_WORKFLOW_KIMI_MAX_TOKENS = 2048
GTM_WORKFLOW_MINI_MAX_TOKENS = 4096
GTM_WORKFLOW_REASONING_MODELS = (
    MINI, QWEN27B, DEEPSEEK_V4_PRO, MISTRAL_LARGE_4, NEMOTRON_SUPER, DEEPSEEK_V41_FLASH, INKLING_SMALL, LUNA,
)


def icp_frontier_max_tokens(model):
    return ICP_FRONTIER_MAX_TOKENS if model in ICP_FRONTIER_MODELS else ICP_OPEN_MAX_TOKENS


def gtm_workflow_max_tokens(model):
    if model == KIMI_K31_PRO:
        return GTM_WORKFLOW_KIMI_MAX_TOKENS
    return GTM_WORKFLOW_MINI_MAX_TOKENS if model in GTM_WORKFLOW_REASONING_MODELS else GTM_WORKFLOW_MAX_TOKENS


MAX_TURNS = 64
MAX_OUTPUT_TOKENS = 4096
MINI_RANKED_MAX_OUTPUT_TOKENS = 8192
RANKED_REASONING_MODELS = (
    MINI, QWEN27B, DEEPSEEK_V4_PRO, KIMI_K31_PRO, DEEPSEEK_V41_FLASH, NEMOTRON_SUPER, INKLING_SMALL, LUNA,
)


def ranked_max_output_tokens(model):
    return MINI_RANKED_MAX_OUTPUT_TOKENS if model in RANKED_REASONING_MODELS else MAX_OUTPUT_TOKENS


SECONDS_PER_EPISODE = 300
EXTENDED_SECONDS_PER_EPISODE = 900
LONG_SECONDS_PER_EPISODE = 2400
# OpenRouter's request prices are dollars per million tokens and per request.
# Sol's ceiling covers Azure's published >=272k long-context tier ($4/$15) while
# normal <272k turns settle at the base $2/$10 rate.
PRICE_LIMITS = {
    SONNET: (2, 10),
    OPUS: (4, 20),
    MINI: (0.0375, 0.15),
    SOL: (4, 15),
    QWEN27B: (0.25, 2.5),
    DEEPSEEK_V4_PRO: (1.5, 3.0),
    KIMI_K31_PRO: (2.5, 10.0),
    MISTRAL_LARGE_4: (1.0, 3.0),
    NEMOTRON_SUPER: (0.3, 1.0),
    DEEPSEEK_V41_FLASH: (0.3, 1.2),
    # Cloudflare and parasail/fp8 list 0.15/0.60, crusoe/fp8 0.21/0.876, cohere/fp8 0.10/0.50, makora/fp8
    # 0.10/0.60, inference-net/fp8[/us] 0.088/0.698, featherless/fp8 0.10/0.60, pareto-inference/fp8
    # 0.075/0.30, relace/prime 0.017/0.50 and relace/fp4 0.10/0.40 on December 14; the ceiling is the 1017
    # release's.
    DEEPSEEK_V41_FLASH_1214: (0.3, 1.2),
    INKLING_SMALL: (0.5, 1.5),
    INTELLECT_4: (0.1, 0.4),
    MUSE_GLIMMER: (0.3, 1.2),
    MISTRAL_5_FLASH: (0.105, 0.30),
    ASTRA: (8, 40),
    MISTRAL_5_NANO: (0.0525, 0.15),
    # Azure's 272k-prompt tier is the ceiling, as for Sol.
    LUNA: (0.2, 0.75),
    OPUS_56: (4, 20),
    FABLE: (8, 40),
    # Include the higher prompt-length tiers, even on the short skill packets.
    HAIKU: (0.5, 2.5),
    SOL_6: (4, 15),
    # primeintellect lists 1.2/4.0 and most other GLM 5.4 routes 1.4/4.4 on December 16; the ceiling is the latter.
    GLM_54: (1.4, 4.4),
    # parasail/fast lists 0.45/1.8 on December 16.
    MINIMAX_M3: (0.45, 1.8),
    # near-ai/fp8 lists 0.08/0.50 on December 17.
    GLM_53_FLASH: (0.08, 0.5),
    # coreweave/bf16 lists 0.06/0.36 on December 25, the maker's own price.
    QWEN4_35B: (0.06, 0.36),
    # Terra's 6144-token input can incur the published $1.25/M cache-write rate; reserve that ceiling.
    TERRA_61: (1.25, 5.0),
    GLM_52: (1.4, 4.4),
}
# A route's own ceiling, by (model, route), where it differs from the model's. nebius/fp8, parasail/fp8 and
# coreweave/fp8 list V4 Pro at 1.32/3.96 (coreweave 1.27 prompt) and pearl-research/fp8 at 1.05/3.2 on December 17.
ROUTE_PRICE_LIMITS = {(DEEPSEEK_V4_PRO, routes[DEEPSEEK_V4_PRO]): (1.32, 3.96)
                      for routes in P_PANEL_PRO_SERVING_PICK_ROUTES}
# inceptron/fp8 listed GLM 5.3 Flash at 0.15/0.50 on December 18, then raised its prompt price to 0.16 the same day
# (completion unchanged). The read stays on this route so the 140 accepted P10 units stay paired; the per-slot cap
# (GLM53_FLASH_RECOVERY_CAP_MICROUSD) and the card's 6.00 USD of subnet emissions still bound spend.
ROUTE_PRICE_LIMITS[(GLM_53_FLASH, P_PANEL_GLM53_FLASH_FALLBACK_ROUTES[GLM_53_FLASH])] = (0.16, 0.5)
ROUTE_PRICE_LIMITS[(GLM_53_FLASH, SALES_GLM53_FLASH_ROUTES[GLM_53_FLASH])] = (0.12, 0.4)


def max_price(model, route=None):
    """The request max_price for this model, on this route when the route has its own ceiling."""
    prompt, completion = ROUTE_PRICE_LIMITS.get((model, route), PRICE_LIMITS[model])
    return {"prompt": prompt, "completion": completion, "request": 0}


REQUIRED_PARAMETERS = {"response_format", "structured_outputs", "max_tokens"}
_UTC_DAYS = frozenset(("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"))


def provider_policy(model, frozen_route=None):
    prompt, completion = PRICE_LIMITS[model]
    route = (SALES_227_ROUTES[model] if model in SALES_227_ROUTES else
             SCORECARD_ROUTES[model] if model in SCORECARD_ROUTES else ALL_ROUTES[model]
             if model in ALL_ROUTES else P_PANEL_SERVING_ROUTES[model]
             if model in P_PANEL_SERVING_ROUTES else P_PANEL_FLASH_1214_ROUTES[model])
    if frozen_route is not None and frozen_route != route:
        recovery_routes = RANKED_SONNET_KIMI_RECOVERY_ROUTE_SETS[1:]
        if model != KIMI_K31_PRO or frozen_route not in {routes[model] for routes in recovery_routes}:
            raise ValueError("unregistered ranked provider route")
        route = frozen_route
    return {"only": [route], "zdr": True, "data_collection": "deny", "allow_fallbacks": False,
            "require_parameters": True, "max_price": {"prompt": prompt, "completion": completion, "request": 0}}


def _check_tariff_tier(tier, limits, *, cache_write_limit=None):
    for key in ("prompt", "completion", "request", "internal_reasoning", "input_cache_read"):
        if key in ("prompt", "completion") and key not in tier:
            raise ValueError("ranked endpoint is missing prompt or completion price")
        rate = Decimal(str(tier.get(key, 0)))
        ceiling = limits["prompt"] if key == "input_cache_read" else limits.get(key, 0)
        if not rate.is_finite() or not 0 <= rate <= Decimal(str(ceiling)) / (1 if key == "request" else 1_000_000):
            raise ValueError("ranked endpoint exceeds its reviewed tariff")
    if cache_write_limit is not None and "input_cache_write" in tier:
        rate = Decimal(str(tier["input_cache_write"]))
        if not rate.is_finite() or not 0 <= rate <= Decimal(str(cache_write_limit)) / 1_000_000:
            raise ValueError("ranked endpoint exceeds its reviewed cache-write tariff")


def _check_tariff_override_window(tier):
    """Validate OpenRouter UTC schedule metadata without widening its price cap."""
    days = tier.get("utc_days")
    if (not isinstance(days, list) or not days or len(days) > len(_UTC_DAYS)
            or any(not isinstance(day, str) or day not in _UTC_DAYS for day in days)
            or len(set(days)) != len(days)):
        raise ValueError("ranked endpoint has malformed UTC pricing schedule")
    has_start = "utc_start" in tier
    has_end = "utc_end" in tier
    if has_start != has_end:
        raise ValueError("ranked endpoint has incomplete UTC pricing schedule")
    for key in ("utc_start", "utc_end"):
        if key not in tier:
            continue
        value = tier[key]
        if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value < 2400:
            raise ValueError("ranked endpoint has malformed UTC pricing schedule")
        if value % 100 >= 60:
            raise ValueError("ranked endpoint has malformed UTC pricing schedule")


def validate_catalog(model, endpoint, route=None):
    """Called after the public catalog reader matched the revision and strict ZDR inventory."""
    if model == TERRA_61:
        limit = endpoint.get("max_completion_tokens")
        if (route != SALES_227_TERRA_ROUTES[model] or type(limit) is not int
                or limit < SALES_227_MAX_OUTPUT_TOKENS[model] or endpoint.get("service_tier") is not None):
            raise ValueError("Sales 227 Terra route, tier or output allowance changed")
    if model == GLM_52:
        limit = endpoint.get("max_completion_tokens")
        if (route != SALES_227_GLM52_ROUTES[model] or endpoint.get("quantization") != "fp8"
                or type(limit) is not int or limit < SALES_227_MAX_OUTPUT_TOKENS[model]
                or endpoint.get("service_tier") is not None):
            raise ValueError("Sales 227 GLM 5.2 route, precision, tier or output allowance changed")
    if model == INTELLECT_4:
        limit = endpoint.get("max_completion_tokens")
        if endpoint.get("quantization") != "mxfp8" or type(limit) is not int or limit < 32768:
            raise ValueError("INTELLECT-4 precision or output allowance changed")
    if model == MUSE_GLIMMER:
        limit = endpoint.get("max_completion_tokens")
        if endpoint.get("quantization") != "fp4" or type(limit) is not int or limit < 32768:
            raise ValueError("Muse Glimmer precision or output allowance changed")
    if model == MISTRAL_5_FLASH:
        limit = endpoint.get("max_completion_tokens")
        if type(limit) is not int or limit < 32768:
            raise ValueError("Mistral 5 Flash output allowance changed")
    if model == MISTRAL_5_NANO:
        limit = endpoint.get("max_completion_tokens")
        if type(limit) is not int or limit < 32768:
            raise ValueError("Mistral 5 Nano output allowance changed")
    if model == QWEN4_35B or SALES_GLM53_FLASH_ROUTES.get(model, "") == route:
        limit = endpoint.get("max_completion_tokens")
        if (endpoint.get("quantization") != "bf16" or type(limit) is not int or limit < 32768
                or "reasoning" not in (endpoint.get("supported_parameters") or ())):
            raise ValueError("Sales 1000 open-model precision, output allowance or reasoning changed")
    supported = set(endpoint.get("supported_parameters") or ())
    if model in (SOL, SOL_6, LUNA, TERRA_61) and "max_completion_tokens" in supported:
        supported = supported | {"max_tokens"}
    if not REQUIRED_PARAMETERS.issubset(supported):
        raise ValueError("ranked endpoint is missing structured output or token limits")
    prices = endpoint.get("pricing")
    if not isinstance(prices, dict):
        raise ValueError("ranked endpoint has unknown or tiered pricing")
    # No typed content, search, cache controls or server-side tools can be requested.
    # Reject any unreviewed override shape or tier exceeding the request max_price ceiling.
    limits = max_price(model, route)
    overrides = prices.get("overrides")
    if model == TERRA_61:
        if overrides != SALES_227_TERRA_CONTEXT_TIER:
            raise ValueError("Sales 227 Terra pricing tier changed")
        # The approved request ceiling is 6,144 input tokens, far below the exact public 272k tier.
        # provider_policy also pins base-tier prices, so this tier cannot be selected for the panel.
        overrides = None
    if model == ASTRA:
        limit = endpoint.get("max_completion_tokens")
        if (route != "openai" or type(limit) is not int or limit < 32768
                or not {"reasoning", "reasoning_effort"} <= supported):
            raise ValueError("Astra route, output allowance or reasoning controls changed")
        # The four digest-pinned blocks fit below this tier even counting one token per byte.
        if overrides != [{"min_prompt_tokens": ASTRA_LONG_CONTEXT, "prompt": "0.000016", "completion": "0.00006",
                          "input_cache_read": "0.0000008", "input_cache_write": "0.00002"}]:
            raise ValueError("Astra long-context tariff changed")
        overrides = None
    if model == FABLE and not {"reasoning", "reasoning_effort"} <= supported:
        raise ValueError("Fable reasoning controls changed")
    if overrides:
        if model not in (SOL, SOL_6, LUNA, HAIKU, DEEPSEEK_V41_FLASH_1214) or not isinstance(overrides, list):
            raise ValueError("ranked endpoint has unknown or tiered pricing")
    try:
        _check_tariff_tier(prices, limits, cache_write_limit=limits["prompt"] if model == TERRA_61 else None)
        for tier in overrides or ():
            scheduled = model == DEEPSEEK_V41_FLASH_1214
            fields = ({"utc_days", "utc_start", "utc_end"} if scheduled else
                      {"min_prompt_tokens", "max_prompt_tokens", "input_cache_write"})
            if model == HAIKU:
                # No cache controls on these requests. Only the public catalog names this extra field.
                fields.add("input_cache_write_1h")
            if not isinstance(tier, dict) or set(tier) - fields - {"prompt", "completion", "input_cache_read"}:
                raise ValueError("ranked endpoint has unknown or tiered pricing")
            if scheduled:
                _check_tariff_override_window(tier)
            _check_tariff_tier({**prices, **tier}, limits)
    except (InvalidOperation, KeyError, TypeError) as exc:
        raise ValueError("ranked endpoint price is invalid") from exc


def wire_bytes(value):
    return contracts.canonical_json(value).encode("utf-8")


def digest(value):
    return sha256(wire_bytes(value)).hexdigest()


def build_request(fixture, model, messages, response_format):
    case = fixture.case
    if case not in ranked_cases.cases() + ranked_cases.cases(True) or model not in ALL_ROUTES:
        raise ValueError("unregistered ranked case or model")
    allowed_schemas = (
        ranked_cases.ACTION_SCHEMA_SHA256,
        getattr(ranked_cases, "STRICT_ACTION_SCHEMA_SHA256", ranked_cases.ACTION_SCHEMA_SHA256),
    )
    expected_schema = digest(fixture.response_format) if hasattr(fixture, "response_format") else ranked_cases.ACTION_SCHEMA_SHA256
    if (len(messages) % 2 or not 2 <= len(messages) <= 2 * MAX_TURNS
            or digest(messages[:2]) != case.ranked_initial_messages_sha256
            or expected_schema not in allowed_schemas
            or digest(response_format) != expected_schema):
        raise ValueError("ranked request differs from the pinned input or schema")
    for index, message in enumerate(messages[2:]):
        if (message.get("role") != ("user" if index % 2 else "assistant")
                or set(message) != {"role", "content"} or not isinstance(message["content"], str)):
            raise ValueError("invalid ranked campaign turn")
    # Vertex does not advertise temperature. Keep this difference visible in the manifest.
    return {"model": model, "messages": messages, "response_format": response_format,
            "max_tokens": ranked_max_output_tokens(model), "provider": provider_policy(model), "usage": {"include": True}}
