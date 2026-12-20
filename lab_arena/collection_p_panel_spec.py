"""Identity and finite slots for the P-panel component gap read: Sonnet against untuned Mini.

Two stages, as Poet-26B `docs/component-gap-read.md` froze them: the 40-unit price check (ten
units per panel) and the 760 remaining units. Each unit runs once on each arm; slot 2n is Sonnet
and slot 2n+1 is Mini on the same unit, so canary slots 0 and 1 are one matched pair.

The open-teacher ceiling read (owner approval of 2026-12-11) runs the six open teachers once on
each of the same units, with the same settings, to measure their ceiling on the panels. It is
three more two-arm rosters per gap-read stage (`TEACHER_STAGES`), each with its own batch, so the
gap read's manifests and batch IDs are untouched. A stage here is only a frozen plan: the database
runs a batch only after a migration registers its roster and approves its receipts.

`rerun` runs the gap read's two arms again on heldout-P8 and V3-BRIEF-REVIEW-DEV (all 200 units of
each) under action protocol v2 (`p_panel_engine_v2.py`). Under v1 a call was {"name", "arguments"},
which reaches the provider with "arguments" first, so a strictly decoding Sonnet chose the tool by
its first argument key and never wrote a file on heldout-P8. v2 keys each call by the tool's name.
contact-P9 and contact-P10 have one tool each, so their v1 results stand. Every other stage, and
every v1 manifest and batch ID, is unchanged.

The reasoning-off open-teacher read (`<pair>_p9p10_off`, Poet-26B docs/component-gap-read.md of
2026-12-13, amended by Poet PR 563) runs the six open teachers once on each of the 400 contact-P9
and contact-P10 units under action protocol v1, with reasoning switched off in every frozen
request, Kimi on baseten/fp8 and a 0.15 USD cap on every slot (Poet PR 569). Units alternate between the two
panels, so slots 0 to 3 are one unit of each panel: the per-teacher canary. The gateway binds a
reasoning-off request to its stage's batch by name; the job-row path never lists these batches,
so a request with reasoning left on is never paid on one of their jobs.

The frontier arm (`opus_<panel>`, December 14, amended by Poet PR 569) runs Claude Opus 5.5 once
on each of the 200 units of contact-P10, contact-P9 (action protocol v1) and heldout-P8 (v2), with
Stage 1's settings and a 0.50 USD cap per slot. GPT-6.2 Sol is skipped: the spec runs it only on an
endpoint that passes the lane's strict zero-retention filter, and every Sol endpoint reports safety
retention. One stage per panel, one slot per unit, so each panel's canary is its first two units
(the roster table fixes canary slots at 0 and 1). The gateway binds their requests to their stage's
batch by name, like the rerun's.

The Sol arm (`sol_<panel>`, same section, amended by Poet PR 569) runs GPT-6.2 Sol once on the same
units in the same order, at 0.30 USD per slot, under the one named exception to the strict
zero-retention filter (collection_prices.SAFETY_RETENTION_ROSTERS): these three rosters alone may
price Sol's safety-retention endpoint, because their inputs are made-up cases and they are
evaluation-only. Each manifest says so (`inputs`, `endpoint_retention`, `training`), every report row
says safety retention was in effect, and no Sol output may enter a training store.

Sol on the openai route (`sol_openai_<panel>`, December 15): the azure route stalled (backoff 900 s) with
most units unrun, so Gavin extended the same allowance to Sol's openai route for the same three panels.
Three more Sol rosters freeze route "openai", the same units in the same order, cap, settings and manifest
fields; only the units the azure rosters never ran are selected on them. The azure rosters retire
(`RETIRED_STAGES`): they keep their batches, accepted runs and reports, and are never claimed or bound again.

Single-model open-teacher rosters (`SOLO_STAGES`, December 14), one panel and one model per stage, one
slot per unit, each bound to its batch by name:

* Wave 1, roster A (Poet PR 687): DeepSeek V4 Pro alone on deepinfra/fp8 with reasoning off, on the
  400 contact-P10 and contact-P9 units (`pro_p10_off`, `pro_p9_off`), with the pair stages' settings
  and 0.15 USD cap. pro_kimi_p9p10_off could not run: Kimi's baseten/fp8 route lacks structured
  output, and its canary receipt holds Kimi's slots. DeepSeek V4 Pro reasoning-off requests now bind
  to these stages; pro_kimi_p9p10_off keeps its batch, and only its Kimi slots can still be paid.
* DeepSeek V4.1 Flash 1214 (Poet PR 688), on Cloudflare, on contact-P10, contact-P9 (v1) and
  heldout-P8 (v2), in two settings: reasoning off (effort "none", `flash1214_<panel>_off`) and the
  provider default (`flash1214_<panel>`, evaluation only), 0.15 USD per slot. Its canary is one unit.
* Flash 1214 again on parasail/fp8 (Poet PR 704): Cloudflare kept rate-limiting it, so the arm reruns
  fresh on six new rosters (`flash1214_parasail_<panel>[_off]`), the same panels, settings, caps and
  one-unit canary. The six Cloudflare stages are retired (`RETIRED_STAGES`): they keep their batches and
  report their rows apart, and the gateway binds no request to them any more.
* Flash 1214 on crusoe/fp8, the backup route of Poet PR 704: parasail/fp8 returned 429 on the first
  canary at concurrency 1, so the arm moves once more (`flash1214_crusoe_<panel>[_off]`), the same
  panels, settings, caps and one-unit canary. The six parasail stages retire as the Cloudflare ones did.
* Flash 1214 by parallel canaries (Poet PRs 724 and 725): crusoe/fp8 returned 429 too, so the arm picks
  its route from nine routes with separate rate-limit pools, in order parasail/fp8, cohere/fp8, makora/fp8,
  inference-net/fp8/us, featherless/fp8, inference-net/fp8, pareto-inference/fp8, relace/prime (fp4) and
  relace/fp4 (`flash1214_pick_<provider>_<panel>[_off]`, `PICK_STAGES`). Each route's
  contact-P10 reasoning-off stage runs a one-unit canary first; the arm then takes the first route in that
  order whose canary is accepted with no 429 and passes the reasoning-off check, and runs all six of that
  route's stages. Every stage names its own route, so the gateway binds a request by its route too. The
  six crusoe stages retire.
* Wave 1, roster B (Poet PR 687): Kimi K3.1 Pro alone on deepinfra/bf16 with reasoning off, on contact-P10
  and contact-P9 (`kimi_p10_off`, `kimi_p9_off`), as roster A. Kimi's reasoning-off requests bind to these
  stages now, never again to pro_kimi_p9p10_off.
* The open-serving screen (Poet card open-serving-p9-screen-2026-12-16, `SERVING_STAGES`): Kimi K3.1 Pro, GLM 5.4,
  DeepSeek V4 Pro and MiniMax M3, each alone at provider-default reasoning on contact-P9, one route each, with the
  solo stages' settings, 0.15 USD slot cap and two-unit canary. Evaluation only; no reply enters a training store.
  These are the only named default-reasoning contact-P9 stages for these models, so Kimi's and V4 Pro's
  default contact-P9 requests bind to them, never to the open-teacher ceiling read's job-row rosters.
  V4 Pro's deepinfra/fp8 canary returned 429, so it re-pilots on four more stages (`PRO_PICK_STAGES`), one
  per fp8 route, each with that route's own price ceiling (ranked_campaign.ROUTE_PRICE_LIMITS).
* Step 1 of the next serving screen (Poet card open-serving-next-panels-2026-12-17, `SERVING_P10_STAGES`): the two
  contact-P9 survivors, Kimi K3.1 Pro on deepinfra/bf16 and DeepSeek V4 Pro on nebius/fp8, each alone at
  provider-default reasoning on contact-P10, with the serving stages' settings, 0.15 USD slot cap and two-unit canary.
  Evaluation only; no reply enters a training store. They are the only named default-reasoning contact-P10 stages for
  these models and routes. A lane interruption (December 17, 17:18Z) failed three of their four canary jobs after
  structured provider replies, and the roster's canary gate holds every later slot until both canary slots are
  accepted. So both rosters retire, keeping their jobs, bills and reports, and the same stages run again as `_r2`
  rosters with the same model, route and settings; their canary is the card's one retry on the same route. V4 Pro's
  r2 roster then hit HTTP 429 from nebius/fp8 on 16 jobs and on the release gate's recovery probe (December 18,
  probe_failed_review), so it retires too, keeping its jobs, bills and reports, and `serving_pro_nebius_p10_r3` runs
  the same model, route and settings. Its canary re-checks the route; its interrupted units get the card's one retry.
  Kimi's r2 roster hit HTTP 429 from deepinfra/bf16 the same way (7 jobs and its recovery probe, December 18), so it
  retires as well and `serving_kimi_p10_r3` runs the same model, route and settings on the same terms.
* GLM 5.3 Flash's contact headroom read (Poet-26B card glm-contact-headroom, Poet PR 1226, `GLM53_FLASH_STAGES`):
  `serving_glm53flash_p9` and `serving_glm53flash_p10`, GLM 5.3 Flash alone on near-ai/fp8 at provider-default
  reasoning and temperature, once on each of Stage 1's 200 contact-P9 and 200 contact-P10 units (the units Sonnet,
  Mini, Kimi and V4 Pro ran), with the serving stages' settings and two-unit canary. Each slot is capped at 11,500
  micro-USD of provider charges, so each panel's roster holds at most 2.30 USD of provider charges (2.99 USD of
  subnet emissions at 13,000 bps), 4.60 USD (5.98 USD) in all. Evaluation only; no reply enters a training store.
  Its near-ai/fp8 contact-P9 canary returned 429 on the first call (December 18), so `serving_glm53flash_p9_r2`
  retries the same units on the same route once, and `serving_glm53flash_inceptron_p9` and `_p10` hold the card's
  fallback route (inceptron/fp8, fixed before any reply), each slot capped at 11,200 micro-USD so that every approved
  scope of the card stays within its 6.00 USD of subnet emissions. 13 of `serving_glm53flash_inceptron_p10`'s slots
  failed (71, 75, 125-134 and 152, December 18); `serving_glm53flash_inceptron_p10_r2` gives those units their one
  retry on the same route, model, units and settings as a new roster (`GLM53_FLASH_RETRY_STAGES`); its 168,000
  micro-USD of slot caps (two-unit canary and the 13 slots) take the card's approvals to 6.22 USD of subnet emissions, so the SUBNET desk releases them
  only against the card's settled spend. The finished
  original roster retires, keeping its jobs, bills and reports, since a request binds to only one named stage.
* Step 2 of the open serving screen (Poet-26B card open-serving-confirm-2026-12-17, `SERVING_P8_STAGES`):
  `serving_pro_nebius_p8`, DeepSeek V4 Pro alone on nebius/fp8 (step 1's route) at provider-default reasoning, once on
  each of Stage 1's 200 frozen heldout-P8 units under action protocol v2, with the serving stages' settings, 0.15 USD
  slot cap and two-unit canary. It is the only named stage that admits V4 Pro on heldout-P8, and only on nebius/fp8.
  Evaluation only; no reply enters a training store.
"""

from __future__ import annotations

from functools import lru_cache
from hashlib import sha256
import json
from typing import NamedTuple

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
# Action protocol v2 stages. None is a teacher stage, so TEACHER_STAGES and its rosters are unchanged.
V2_STAGES = ("rerun",)
RERUN_PANELS = ("heldout-P8", "V3-BRIEF-REVIEW-DEV")
OFF_EXPERIMENT = "prospecting-open-teacher-reasoning-off-v1"
OFF_PANELS = ("contact-P9", "contact-P10")
OFF_STAGES = tuple(f"{pair}_p9p10_off" for pair in campaign.OFF_TEACHER_PAIRS)
# One unit of each panel on both arms: the queue-priority canary receipt of an off stage.
OFF_CANARY_SLOTS = 4
FRONTIER_EXPERIMENT = "prospecting-frontier-arms-v1"
# Stage -> (panel, action protocol), in the spec's batch order.
FRONTIER_PANELS = {"opus_p10": ("contact-P10", "v1"), "opus_p9": ("contact-P9", "v1"),
                   "opus_p8": ("heldout-P8", "v2")}
FRONTIER_STAGES = tuple(FRONTIER_PANELS)
FRONTIER_CAPS_MICROUSD = {route.OPUS: 500_000}
# The Sol arm: stage -> (panel, action protocol), in the spec's batch order, on the Opus arm's units.
SOL_PANELS = {"sol_p10": ("contact-P10", "v1"), "sol_p9": ("contact-P9", "v1"),
              "sol_p8": ("heldout-P8", "v2"),
              "sol_openai_p10": ("contact-P10", "v1"), "sol_openai_p9": ("contact-P9", "v1"),
              "sol_openai_p8": ("heldout-P8", "v2")}
# The route each Sol stage froze: azure first (954), then openai for the same panels (December 15).
SOL_STAGE_ROUTES = {"sol_p10": route.P_PANEL_SOL_ROUTES, "sol_p9": route.P_PANEL_SOL_ROUTES,
                    "sol_p8": route.P_PANEL_SOL_ROUTES, "sol_openai_p10": route.P_PANEL_SOL_OPENAI_ROUTES,
                    "sol_openai_p9": route.P_PANEL_SOL_OPENAI_ROUTES, "sol_openai_p8": route.P_PANEL_SOL_OPENAI_ROUTES}
SOL_STAGES = tuple(SOL_PANELS)
SOL_CAPS_MICROUSD = {route.SOL: 300_000}
# What a Sol stage's manifest declares; collection_prices checks every field before its allowance.
SOL_MANIFEST_FIELDS = {"inputs": "synthetic", "endpoint_retention": "safety_retention",
                       "training": "quarantined"}
# Single-model open-teacher stages: stage -> (panel, action protocol, model, reasoning off, route), in
# run order. The route is frozen into each stage's manifest, so it is part of the batch ID.
_PRO_ROUTE = route.P_PANEL_PRO_ROUTES[route.DEEPSEEK_V4_PRO]
_FLASH_CLOUDFLARE = route.P_PANEL_FLASH_1214_CLOUDFLARE_ROUTES[route.DEEPSEEK_V41_FLASH_1214]
_FLASH_PARASAIL = route.P_PANEL_FLASH_1214_PARASAIL_ROUTES[route.DEEPSEEK_V41_FLASH_1214]
_FLASH_ROUTE = route.P_PANEL_FLASH_1214_CRUSOE_ROUTES[route.DEEPSEEK_V41_FLASH_1214]
# The nine candidate routes of Poet PRs 724 and 725, in their order, by the name each stage carries.
PICK_ROUTES = dict(zip(("parasail", "cohere", "makora", "inferencenetus", "featherless", "inferencenet",
                        "pareto", "relaceprime", "relacefp4"),
                       (routes[route.DEEPSEEK_V41_FLASH_1214] for routes in route.P_PANEL_FLASH_1214_PICK_ROUTES)))
_FLASH_PANELS = (("p10_off", "contact-P10", "v1", True), ("p9_off", "contact-P9", "v1", True),
                 ("p8_off", "heldout-P8", "v2", True), ("p10", "contact-P10", "v1", False),
                 ("p9", "contact-P9", "v1", False), ("p8", "heldout-P8", "v2", False))
_KIMI_ROUTE = route.P_PANEL_KIMI_ROUTES[route.KIMI_K31_PRO]
SERVING_EXPERIMENT = "open-serving-p9-screen-v1"
# The open-serving screen's stages, in the card's model order: stage -> (model, route).
SERVING_TABLE = {
    "serving_kimi_p9": (route.KIMI_K31_PRO, route.ALL_ROUTES[route.KIMI_K31_PRO]),
    "serving_glm_p9": (route.GLM_54, route.P_PANEL_GLM_ROUTES[route.GLM_54]),
    "serving_pro_p9": (route.DEEPSEEK_V4_PRO, route.ALL_ROUTES[route.DEEPSEEK_V4_PRO]),
    "serving_minimax_p9": (route.MINIMAX_M3, route.P_PANEL_MINIMAX_ROUTES[route.MINIMAX_M3]),
}
SERVING_STAGES = tuple(SERVING_TABLE)
# DeepSeek V4 Pro's serving re-pilot (December 17): its deepinfra/fp8 canary returned 429, so it runs again on four
# fp8 routes, one stage each, in this order; the arm takes the first whose canary is accepted with no 429.
PRO_PICK_TABLE = {f"serving_pro_{name}_p9": (route.DEEPSEEK_V4_PRO, routes[route.DEEPSEEK_V4_PRO])
                  for name, routes in zip(("nebius", "coreweave", "parasail", "pearl"),
                                          route.P_PANEL_PRO_SERVING_PICK_ROUTES)}
PRO_PICK_STAGES = tuple(PRO_PICK_TABLE)
SERVING_P10_EXPERIMENT = "open-serving-next-panels-v1"
# Step 1 of the next serving screen (December 17): the two contact-P9 survivors on contact-P10, each on the route it
# passed P9 on: stage -> (model, route).
SERVING_P10_TABLE = {
    "serving_kimi_p10": (route.KIMI_K31_PRO, SERVING_TABLE["serving_kimi_p9"][1]),
    "serving_pro_nebius_p10": (route.DEEPSEEK_V4_PRO, PRO_PICK_TABLE["serving_pro_nebius_p9"][1]),
}
# Their second rosters (December 18), after the lane interruption held both first rosters at the canary gate.
SERVING_P10_TABLE |= {stage + "_r2": row for stage, row in SERVING_P10_TABLE.items()}
# V4 Pro's third roster (December 18): Nebius returned 429 on 16 r2 jobs and on the release gate's recovery probe, so
# the r2 roster sits at probe_failed_review. The same model, route and units run again as `_r3`.
SERVING_P10_TABLE["serving_pro_nebius_p10_r3"] = SERVING_P10_TABLE["serving_pro_nebius_p10"]
# Kimi's third roster (December 18): deepinfra/bf16 returned 429 on 7 r2 jobs and on the recovery probe in turn.
SERVING_P10_TABLE["serving_kimi_p10_r3"] = SERVING_P10_TABLE["serving_kimi_p10"]
SERVING_P10_STAGES = tuple(SERVING_P10_TABLE)
GLM53_FLASH_EXPERIMENT = "glm-contact-headroom-v1"
# GLM 5.3 Flash's contact headroom read (card glm-contact-headroom): stage -> (panel, model, route).
GLM53_FLASH_TABLE = {
    "serving_glm53flash_p9": ("contact-P9", route.GLM_53_FLASH, route.P_PANEL_GLM53_FLASH_ROUTES[route.GLM_53_FLASH]),
    "serving_glm53flash_p10": ("contact-P10", route.GLM_53_FLASH, route.P_PANEL_GLM53_FLASH_ROUTES[route.GLM_53_FLASH]),
}
GLM53_FLASH_STAGES = tuple(GLM53_FLASH_TABLE)
# The near-ai/fp8 P9 canary returned 429 on its first call (December 18): one recovery retry of the same units on the
# same route, as a new roster, and the card's fallback route on both panels if the retry returns 429 again.
GLM53_FLASH_RECOVERY_TABLE = {
    "serving_glm53flash_p9_r2": ("contact-P9", route.GLM_53_FLASH, route.P_PANEL_GLM53_FLASH_ROUTES[route.GLM_53_FLASH]),
    "serving_glm53flash_inceptron_p9": (
        "contact-P9", route.GLM_53_FLASH, route.P_PANEL_GLM53_FLASH_FALLBACK_ROUTES[route.GLM_53_FLASH]),
    "serving_glm53flash_inceptron_p10": (
        "contact-P10", route.GLM_53_FLASH, route.P_PANEL_GLM53_FLASH_FALLBACK_ROUTES[route.GLM_53_FLASH]),
}
GLM53_FLASH_RECOVERY_STAGES = tuple(GLM53_FLASH_RECOVERY_TABLE)
# The inceptron/fp8 P10 roster's one retry (December 18): the same panel, model, route and units as a new roster, for
# its 13 failed slots only (GLM53_FLASH_P10_RETRY_SLOTS). The original roster retires (RETIRED_STAGES) and keeps its
# jobs, bills and reports.
GLM53_FLASH_RETRY_TABLE = {
    "serving_glm53flash_inceptron_p10_r2": GLM53_FLASH_RECOVERY_TABLE["serving_glm53flash_inceptron_p10"],
}
GLM53_FLASH_RETRY_STAGES = tuple(GLM53_FLASH_RETRY_TABLE)
GLM53_FLASH_P10_RETRY_SLOTS = (71, 75, *range(125, 135), 152)
# The card's per-panel cap: 200 slots x 11,500 = 2,300,000 micro-USD of provider charges (2.99 USD of subnet emissions).
GLM53_FLASH_CAP_MICROUSD = 11_500
# The recovery and fallback stages' per-slot cap. Every approved scope across the card's rosters stays within the
# card's 4,615,384 micro-USD of provider charges (6.00 USD of subnet emissions at 13,000 bps): 1006's spent P9 canary
# (23,000) and P10 roster (2,300,000), the retry roster (200 x 11,200) and the two fallback canaries (4 x 11,200).
GLM53_FLASH_RECOVERY_CAP_MICROUSD = 11_200
SERVING_P8_EXPERIMENT = "open-serving-confirm-v1"
# Step 2 of the open serving screen (December 18): V4 Pro alone on heldout-P8 (v2), on the route step 1 read P10 on:
# stage -> (model, route).
SERVING_P8_TABLE = {"serving_pro_nebius_p8": (route.DEEPSEEK_V4_PRO, SERVING_P10_TABLE["serving_pro_nebius_p10_r3"][1])}
SERVING_P8_STAGES = tuple(SERVING_P8_TABLE)
SOLO_STAGES_TABLE = {
    "pro_p10_off": ("contact-P10", "v1", route.DEEPSEEK_V4_PRO, True, _PRO_ROUTE),
    "pro_p9_off": ("contact-P9", "v1", route.DEEPSEEK_V4_PRO, True, _PRO_ROUTE),
    "flash1214_p10_off": ("contact-P10", "v1", route.DEEPSEEK_V41_FLASH_1214, True, _FLASH_CLOUDFLARE),
    "flash1214_p9_off": ("contact-P9", "v1", route.DEEPSEEK_V41_FLASH_1214, True, _FLASH_CLOUDFLARE),
    "flash1214_p8_off": ("heldout-P8", "v2", route.DEEPSEEK_V41_FLASH_1214, True, _FLASH_CLOUDFLARE),
    "flash1214_p10": ("contact-P10", "v1", route.DEEPSEEK_V41_FLASH_1214, False, _FLASH_CLOUDFLARE),
    "flash1214_p9": ("contact-P9", "v1", route.DEEPSEEK_V41_FLASH_1214, False, _FLASH_CLOUDFLARE),
    "flash1214_p8": ("heldout-P8", "v2", route.DEEPSEEK_V41_FLASH_1214, False, _FLASH_CLOUDFLARE),
    "flash1214_parasail_p10_off": ("contact-P10", "v1", route.DEEPSEEK_V41_FLASH_1214, True, _FLASH_PARASAIL),
    "flash1214_parasail_p9_off": ("contact-P9", "v1", route.DEEPSEEK_V41_FLASH_1214, True, _FLASH_PARASAIL),
    "flash1214_parasail_p8_off": ("heldout-P8", "v2", route.DEEPSEEK_V41_FLASH_1214, True, _FLASH_PARASAIL),
    "flash1214_parasail_p10": ("contact-P10", "v1", route.DEEPSEEK_V41_FLASH_1214, False, _FLASH_PARASAIL),
    "flash1214_parasail_p9": ("contact-P9", "v1", route.DEEPSEEK_V41_FLASH_1214, False, _FLASH_PARASAIL),
    "flash1214_parasail_p8": ("heldout-P8", "v2", route.DEEPSEEK_V41_FLASH_1214, False, _FLASH_PARASAIL),
    "kimi_p10_off": ("contact-P10", "v1", route.KIMI_K31_PRO, True, _KIMI_ROUTE),
    "kimi_p9_off": ("contact-P9", "v1", route.KIMI_K31_PRO, True, _KIMI_ROUTE),
    "flash1214_crusoe_p10_off": ("contact-P10", "v1", route.DEEPSEEK_V41_FLASH_1214, True, _FLASH_ROUTE),
    "flash1214_crusoe_p9_off": ("contact-P9", "v1", route.DEEPSEEK_V41_FLASH_1214, True, _FLASH_ROUTE),
    "flash1214_crusoe_p8_off": ("heldout-P8", "v2", route.DEEPSEEK_V41_FLASH_1214, True, _FLASH_ROUTE),
    "flash1214_crusoe_p10": ("contact-P10", "v1", route.DEEPSEEK_V41_FLASH_1214, False, _FLASH_ROUTE),
    "flash1214_crusoe_p9": ("contact-P9", "v1", route.DEEPSEEK_V41_FLASH_1214, False, _FLASH_ROUTE),
    "flash1214_crusoe_p8": ("heldout-P8", "v2", route.DEEPSEEK_V41_FLASH_1214, False, _FLASH_ROUTE),
} | {
    f"flash1214_pick_{name}_{suffix}": (panel, protocol, route.DEEPSEEK_V41_FLASH_1214, off, tag)
    for name, tag in PICK_ROUTES.items() for suffix, panel, protocol, off in _FLASH_PANELS
}
SOLO_STAGES_TABLE |= {stage: ("contact-P9", "v1", model, False, tag)
                      for stage, (model, tag) in (SERVING_TABLE | PRO_PICK_TABLE).items()}
SOLO_STAGES_TABLE |= {stage: ("contact-P10", "v1", model, False, tag) for stage, (model, tag) in SERVING_P10_TABLE.items()}
SOLO_STAGES_TABLE |= {stage: (panel, "v1", model, False, tag)
                      for stage, (panel, model, tag) in (GLM53_FLASH_TABLE | GLM53_FLASH_RECOVERY_TABLE).items()}
SOLO_STAGES_TABLE |= {stage: ("heldout-P8", "v2", model, False, tag) for stage, (model, tag) in SERVING_P8_TABLE.items()}
SOLO_STAGES_TABLE |= {stage: (panel, "v1", model, False, tag) for stage, (panel, model, tag) in GLM53_FLASH_RETRY_TABLE.items()}
# Each route's six Poet PR 724 stages, contact-P10 reasoning off (its canary) first.
PICK_STAGES = {name: tuple(f"flash1214_pick_{name}_{suffix}" for suffix, *_ in _FLASH_PANELS) for name in PICK_ROUTES}
# The worker and offline planner use one selection, order and route map. The
# shipped empty registry does not publish a stage. No runtime pin override.
CONTACT_CARD = "contact-independent-v1"
CONTACT_ARMS = {
    "ci1_sonnet": (route.SONNET, campaign.route(route.SONNET)),
    "ci1_kimi": SERVING_P10_TABLE["serving_kimi_p10_r3"],
    "ci1_pro": SERVING_P10_TABLE["serving_pro_nebius_p10_r3"],
    "ci1_opus": (route.OPUS, campaign.route(route.OPUS)),
}
CONTACT_STAGES = tuple(CONTACT_ARMS) if bank.CASES_CLEAR_SHA256 == bank.CONTACT_V1_REGISTRY_SHA256 else ()
for _name in CONTACT_STAGES:
    _model, _route = CONTACT_ARMS[_name]
    SOLO_STAGES_TABLE[_name] = (CONTACT_CARD, "clear", _model, False, _route)
SOLO_STAGES = tuple(SOLO_STAGES_TABLE)
SOLO_OFF_STAGES = tuple(stage for stage, row in SOLO_STAGES_TABLE.items() if row[3])
# Stages the gateway binds nothing to any more (Flash 1214 on Cloudflare, then on parasail/fp8 and on
# crusoe/fp8; Sol on azure since December 15; step 1's first contact-P10 rosters since December 18). They keep their manifests, batches and reports; their slots
# can never be paid, and the runner never claims them.
RETIRED_STAGES = ("sol_p10", "sol_p9", "sol_p8", "serving_kimi_p10", "serving_pro_nebius_p10",
                  "flash1214_p10_off", "flash1214_p9_off", "flash1214_p8_off",
                  "flash1214_p10", "flash1214_p9", "flash1214_p8",
                  "flash1214_parasail_p10_off", "flash1214_parasail_p9_off", "flash1214_parasail_p8_off",
                  "flash1214_parasail_p10", "flash1214_parasail_p9", "flash1214_parasail_p8",
                  "flash1214_crusoe_p10_off", "flash1214_crusoe_p9_off", "flash1214_crusoe_p8_off",
                  "flash1214_crusoe_p10", "flash1214_crusoe_p9", "flash1214_crusoe_p8",
                  # Superseded by serving_glm53flash_p9_r2 (same units, route and model) after its canary's 429.
                  "serving_glm53flash_p9",
                  # Superseded by serving_pro_nebius_p10_r3 (same units, route and model) after nebius/fp8's 429s.
                  "serving_pro_nebius_p10_r2",
                  # Superseded by serving_kimi_p10_r3 (same units, route and model) after deepinfra/bf16's 429s.
                  "serving_kimi_p10_r2",
                  # Finished (187 accepted, 13 failed); its failed slots' one retry runs as serving_glm53flash_inceptron_p10_r2
                  # (same units, route and model), and a request can bind to only one named stage.
                  "serving_glm53flash_inceptron_p10")
SOLO_CAP_MICROUSD = 150_000
# A single-model stage's per-slot cap where it differs from SOLO_CAP_MICROUSD.
SOLO_STAGE_CAPS_MICROUSD = dict.fromkeys(GLM53_FLASH_STAGES, GLM53_FLASH_CAP_MICROUSD) | dict.fromkeys(
    GLM53_FLASH_RECOVERY_STAGES + GLM53_FLASH_RETRY_STAGES, GLM53_FLASH_RECOVERY_CAP_MICROUSD)
SOLO_STAGE_CAPS_MICROUSD.update({
    name: FRONTIER_CAPS_MICROUSD.get(CONTACT_ARMS[name][0], SOLO_CAP_MICROUSD) for name in CONTACT_STAGES
})
# One unit per stage for Flash 1214 (its card's 6-slot canary); the first two units otherwise.
# GLM 5.3 Flash's inceptron/fp8 read (LAB COORDINATOR, Dec 18) runs its pilot at concurrency 1, one slot per
# release: a one-slot canary, then one-slot receipts. One miner claimed the near-ai pilot's slots in parallel.
GLM53_FLASH_SERIAL_STAGES = ("serving_glm53flash_inceptron_p9", "serving_glm53flash_inceptron_p10")
SOLO_CANARY_SLOTS = {stage: 1 if row[2] == route.DEEPSEEK_V41_FLASH_1214 or stage in GLM53_FLASH_SERIAL_STAGES else 2
                     for stage, row in SOLO_STAGES_TABLE.items()}
# Stages the gateway binds to their batch by name from the request alone (v1 consume with p_batch).
# A reasoning-off stage is bound by reasoning_off_stage instead.
NAMED_STAGES = V2_STAGES + FRONTIER_STAGES + tuple(stage for stage in SOL_STAGES if stage not in RETIRED_STAGES) + tuple(
    stage for stage in SOLO_STAGES if stage not in SOLO_OFF_STAGES and stage not in RETIRED_STAGES)
ALL_STAGES = STAGES + TEACHER_STAGES + V2_STAGES + OFF_STAGES + FRONTIER_STAGES + SOL_STAGES + SOLO_STAGES
ACTION_PROTOCOL = bank.ACTION_PROTOCOLS["v1"]
_SLOTS = {CONTACT_CARD: 20, "price_check": 80, "remainder": 1520, "rerun": 800, "p9p10": 800,
          "contact-P10": 200, "contact-P9": 200, "heldout-P8": 200}
# RESEARCH LAB, 2026-12-11, within the 60 USD Gavin approved for the read: every slot of an
# open-teacher price check after its canary pair (slots 2 to 79) may spend at most 0.15 USD of
# provider charges, about 5x the largest settled canary. The batch keeps its manifest, batch ID and
# per-model caps, so the canary pair keeps its ranked caps and digests. The database enforces the
# same per-slot cap (`arena_ops.slot_cap_override_v1`, migration 931).
CAPPED_STAGES = tuple(f"{pair}_price_check" for pair in campaign.TEACHER_PAIRS)
CAPPED_SLOT_MICROUSD = 150_000


class StageRoster(NamedTuple):
    """Immutable execution fields shared by a prepared P-panel stage."""

    batch_id: str
    slots: tuple[tuple, ...]
    units: tuple[str, ...]
    models: tuple[str, ...]

    def unit_for_slot(self, slot: int) -> str:
        return self.units[slot // len(self.models)]


def slot_cap(stage: str, slot: int, model: str) -> int:
    """A slot's spend cap: the model's ranked cap, or the capped price-check remainder's 0.15 USD."""
    if stage in CAPPED_STAGES and type(slot) is int and 2 <= slot < _SLOTS["price_check"]:
        return CAPPED_SLOT_MICROUSD
    if stage in OFF_STAGES:
        return campaign.OFF_CAP_MICROUSD
    if stage in FRONTIER_STAGES:
        return FRONTIER_CAPS_MICROUSD[model]
    if stage in SOL_STAGES:
        return SOL_CAPS_MICROUSD[model]
    if stage in SOLO_STAGES:
        return SOLO_STAGE_CAPS_MICROUSD.get(stage, SOLO_CAP_MICROUSD)
    return campaign.ROSTER_CAPS_MICROUSD[model]


def stage_reasoning_off(stage: str) -> bool:
    """Whether a stage's frozen requests switch reasoning off."""
    stage_arms(stage)
    return stage in OFF_STAGES or stage in SOLO_OFF_STAGES


def stage_routes(stage: str) -> dict[str, str]:
    """The route of each of a stage's models, as frozen into its manifest."""
    off = stage_reasoning_off(stage)
    if stage in SOLO_STAGES:
        return {SOLO_STAGES_TABLE[stage][2]: SOLO_STAGES_TABLE[stage][4]}
    if stage in SOL_STAGES:
        return dict(SOL_STAGE_ROUTES[stage])
    if stage in OFF_STAGES:
        # The pair stages keep the routes they were registered with (Kimi on baseten/fp8).
        return {model: route.P_PANEL_OFF_ROUTES[model] for model in stage_models(stage)}
    return {model: campaign.route(model, off) for model in stage_models(stage)}


def stage_caps(stage: str) -> dict[str, int]:
    """Each model's per-run cap on a stage's roster (the capped price-check slots are set per slot)."""
    if stage in SOLO_STAGES:
        return {model: SOLO_STAGE_CAPS_MICROUSD.get(stage, SOLO_CAP_MICROUSD) for model in stage_models(stage)}
    if stage_reasoning_off(stage):
        return {model: campaign.OFF_CAP_MICROUSD for model in stage_models(stage)}
    if stage in FRONTIER_STAGES:
        return {model: FRONTIER_CAPS_MICROUSD[model] for model in stage_models(stage)}
    if stage in SOL_STAGES:
        return {model: SOL_CAPS_MICROUSD[model] for model in stage_models(stage)}
    return {model: campaign.ROSTER_CAPS_MICROUSD[model] for model in stage_models(stage)}


def canary_size(stage: str) -> int:
    """How many leading slots a stage's canary receipt holds."""
    if stage in SOLO_STAGES:
        return SOLO_CANARY_SLOTS[stage]
    return OFF_CANARY_SLOTS if stage_reasoning_off(stage) else 2


def reasoning_off_stage(model: str, unit: str, protocol: str = "v1", on_route: str | None = None) -> str | None:
    """The one reasoning-off stage that runs `model` on `unit` under `protocol` (on `on_route`, when
    given: Flash 1214's candidate stages share their units and differ only by route), if any.

    A single-model stage supersedes a pair stage for its model: DeepSeek V4 Pro's and Kimi K3.1 Pro's
    reasoning-off requests bind to their own stages, never again to pro_kimi_p9p10_off. A retired stage
    binds nothing."""
    found = [stage for stage in SOLO_OFF_STAGES if model in stage_models(stage)
             and stage not in RETIRED_STAGES
             and (on_route is None or stage_routes(stage)[model] == on_route)
             and stage_protocol(stage) == protocol and unit in stage_units(stage)]
    if not found and protocol == "v1" and not any(model in stage_models(stage) for stage in SOLO_OFF_STAGES):
        found = [stage for stage in OFF_STAGES
                 if model in stage_models(stage) and unit in _units_for_scope("p9p10")]
    if len(found) > 1:
        raise ValueError("P-panel reasoning-off model is in more than one stage")
    return found[0] if found else None


def stage_arms(stage: str):
    """A stage's experiment, split, the gap-read stage whose units it runs, and its two models."""
    if stage in CONTACT_STAGES:
        return CONTACT_CARD, "audit_pilot", CONTACT_CARD, (CONTACT_ARMS[stage][0],)
    if stage in STAGES or stage in V2_STAGES:
        return EXPERIMENT, "component_gap_read", stage, campaign.MODELS
    if stage in FRONTIER_STAGES:
        return FRONTIER_EXPERIMENT, "frontier_arms_read", FRONTIER_PANELS[stage][0], campaign.FRONTIER_MODELS
    if stage in SOL_STAGES:
        return FRONTIER_EXPERIMENT, "frontier_arms_read", SOL_PANELS[stage][0], campaign.SOL_MODELS
    if stage in SERVING_STAGES:
        return SERVING_EXPERIMENT, "open_serving_screen", "contact-P9", (SERVING_TABLE[stage][0],)
    if stage in PRO_PICK_STAGES:
        return SERVING_EXPERIMENT, "open_serving_screen", "contact-P9", (PRO_PICK_TABLE[stage][0],)
    if stage in SERVING_P10_STAGES:
        return SERVING_P10_EXPERIMENT, "open_serving_screen", "contact-P10", (SERVING_P10_TABLE[stage][0],)
    if stage in SERVING_P8_STAGES:
        return SERVING_P8_EXPERIMENT, "open_serving_screen", "heldout-P8", (SERVING_P8_TABLE[stage][0],)
    if stage in GLM53_FLASH_STAGES + GLM53_FLASH_RECOVERY_STAGES + GLM53_FLASH_RETRY_STAGES:
        panel, model, _ = (GLM53_FLASH_TABLE | GLM53_FLASH_RECOVERY_TABLE | GLM53_FLASH_RETRY_TABLE)[stage]
        return GLM53_FLASH_EXPERIMENT, "open_serving_screen", panel, (model,)
    if stage in SOLO_STAGES:
        panel, _, model, off, _ = SOLO_STAGES_TABLE[stage]
        split = "open_teacher_reasoning_off_read" if off else "open_teacher_provider_default_read"
        return OFF_EXPERIMENT, split, panel, (model,)
    for pair, models in campaign.OFF_TEACHER_PAIRS.items():
        if stage == f"{pair}_p9p10_off":
            return OFF_EXPERIMENT, "open_teacher_reasoning_off_read", "p9p10", models
    for pair, models in campaign.TEACHER_PAIRS.items():
        for units_of in STAGES:
            if stage == f"{pair}_{units_of}":
                return TEACHER_EXPERIMENT, "open_teacher_ceiling_read", units_of, models
    raise ValueError("unknown P-panel stage")


def stage_models(stage: str) -> tuple[str, ...]:
    return stage_arms(stage)[3]


def stage_protocol(stage: str) -> str:
    """The action protocol a stage's engine, manifest, requests and replays use."""
    stage_arms(stage)
    if stage in FRONTIER_STAGES:
        return FRONTIER_PANELS[stage][1]
    if stage in SOL_STAGES:
        return SOL_PANELS[stage][1]
    if stage in SOLO_STAGES:
        return SOLO_STAGES_TABLE[stage][1]
    return "v2" if stage in V2_STAGES else "v1"


def protocol_stage(protocol: str, model: str | None = None, unit: str | None = None,
                   on_route: str | None = None) -> str | None:
    """The one named stage that runs this protocol (and model, unit and the model's route, when given);
    None when there is none. A v1 request with no named stage keeps the job-row path; a v2 request always
    needs one."""
    if protocol == "v1" and model is None:
        return None
    stages = [stage for stage in NAMED_STAGES if stage_protocol(stage) == protocol
              and (model is None or model in stage_models(stage))
              and (on_route is None or model is None or stage_routes(stage)[model] == on_route)
              and (unit is None or unit in _units_for_scope(stage_arms(stage)[2]))]
    if len(stages) > 1:
        raise ValueError("P-panel protocol names no single stage")
    return stages[0] if stages else None


def contact_pilot_rows(rows):
    """Use only the first five cases per writer and family in the reviewed bank order."""
    groups = {f"{writer}-{family}": [] for writer in "AB" for family in ("P9", "P10")}
    units = []
    selected = []
    for row in rows:
        unit = row["unit"]
        card, _, cid = unit.partition(":")
        group = cid.rpartition("-")[0]
        if (card != CONTACT_CARD or group not in groups or not bank.CLEAR_CASE_ID.fullmatch(cid)
                or row["scenario_id"] != bank.scenario_id(unit) or (units and unit <= units[-1])):
            raise ValueError("invalid, duplicate or unordered case")
        units.append(unit)
        groups[group].append(cid)
        if len(groups[group]) <= 5:
            selected.append(row)
    if any(len(group) != 66 for group in groups.values()):
        raise ValueError("unexpected writer/family counts")
    return selected


@lru_cache(maxsize=len(_SLOTS))
def _units_for_scope(units_of: str) -> tuple[str, ...]:
    """Teacher stages share the same frozen unit order as the matching gap-read stage."""
    if units_of == CONTACT_CARD and CONTACT_STAGES:
        return tuple(r["unit"] for r in contact_pilot_rows(bank.manifest("clear")["cases"]))
    if units_of == "rerun":
        return tuple(unit for unit in bank.units() if bank.parse_unit(unit)[0] in RERUN_PANELS)
    if units_of in bank.PANELS:
        return tuple(unit for unit in bank.units() if bank.parse_unit(unit)[0] == units_of)
    if units_of == "p9p10":
        # Alternate the panels in bank order, so every unit pair holds one unit of each panel.
        by_panel = [[unit for unit in bank.units() if bank.parse_unit(unit)[0] == panel] for panel in OFF_PANELS]
        if len({len(units) for units in by_panel}) != 1:
            raise ValueError("P-panel reasoning-off panels differ in size")
        return tuple(unit for pair in zip(*by_panel) for unit in pair)
    if units_of not in ("price_check", "remainder"):
        raise ValueError("unknown P-panel unit scope")
    checked = bank.price_check_units()
    if units_of == "price_check":
        return tuple(checked)
    chosen = set(checked)
    return tuple(unit for unit in bank.units() if unit not in chosen)


def stage_units(stage: str) -> list[str]:
    """Return a mutable copy of the frozen unit order for one stage."""
    return list(_units_for_scope(stage_arms(stage)[2]))


@lru_cache(maxsize=len(ALL_STAGES))
def _plan(stage: str) -> tuple[bytes, StageRoster]:
    experiment, split, units_of, models = stage_arms(stage)
    units = _units_for_scope(units_of)
    protocol = stage_protocol(stage)
    width = 1 if stage in FRONTIER_STAGES + SOL_STAGES + SOLO_STAGES else 2
    return _freeze(stage, experiment, split, protocol, models, stage_routes(stage), stage_caps(stage),
                   bank.pins(protocol)[0], units, [dict(bank.case(unit, protocol)) for unit in units],
                   width=width, size=_SLOTS[units_of], cap_for=slot_cap)


def _freeze(stage, experiment, split, protocol, models, routes, caps, cases_sha256, units, cases, *,
            width, size, cap_for):
    """Encode the same batch identity for review and execution. Only _plan loads registered stages."""
    if units != tuple(case["unit"] for case in cases):
        raise ValueError("P-panel case order differs from the roster")
    engine_sha256 = bank.pins(protocol)[1]
    settings = {"action_protocol": bank.ACTION_PROTOCOLS[protocol], "max_turns": bank.MAX_TURNS,
                "max_output_tokens": campaign.MAX_OUTPUT_TOKENS,
                "seconds_per_unit": campaign.SECONDS_PER_UNIT,
                "provider_temperature": "provider_default", "provider_reasoning": "provider_default"}
    if stage in OFF_STAGES or stage in SOLO_OFF_STAGES:
        settings["provider_reasoning"] = "off"
    if stage in SOLO_OFF_STAGES and models[0] in campaign.REASONING_OFF_OPTIONS:
        settings["provider_reasoning"] = "off (effort none)"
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
        "harness_commit": bank.harness_commit(protocol),
        "cases_sha256": cases_sha256,
        "engine_sha256": engine_sha256,
        "settings": settings,
        "arms": [{"model": model, "revision": route.REVISIONS[model], "route": routes[model],
                  "repeats": 1, "budget_microusd": caps[model]} for model in models],
        "cases": cases,
    }
    if stage in SOL_STAGES:
        manifest.update(SOL_MANIFEST_FIELDS)
    blob = json.dumps(manifest, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                      allow_nan=False).encode()
    batch = "pool-" + sha256(blob).hexdigest()
    slots = tuple((batch, index * len(models) + arm, bank.scenario_id(unit), model, 1,
                   cap_for(stage, index * len(models) + arm, model))
                  for index, unit in enumerate(units) for arm, model in enumerate(models))
    pair = sum(caps[model] for model in models)
    if (len(models) != width or len(slots) != size
            or sum(slot[-1] for slot in slots[:len(models)]) > pair
            or sum(slot[-1] for slot in slots) > pair * len(units)):
        raise ValueError("P-panel plan exceeds the authorized scope")
    # Only immutable data crosses the cache boundary. The exact bytes used to
    # derive the batch ID also supply fresh documents for load() and plan().
    return blob, StageRoster(batch, slots, units, models)


def plan(stage: str = "price_check"):
    blob, roster = _plan(stage)
    return json.loads(blob), roster.batch_id, [list(slot) for slot in roster.slots]


def stage_roster(stage: str) -> StageRoster:
    """Return the execution roster without materializing an editable manifest."""
    return _plan(stage)[1]


def batch_id(stage: str = "price_check") -> str:
    return stage_roster(stage).batch_id


def load(raw):
    from lab_arena.collection_experiment import Experiment
    from lab_arena.collection_judge import BatchPolicy
    stage = raw.get("stage") if isinstance(raw, dict) else None
    if stage not in ALL_STAGES:
        raise ValueError("P-panel offer names no known stage")
    blob, roster = _plan(stage)
    manifest = json.loads(blob)
    if raw != manifest:
        raise ValueError("P-panel offer differs from the frozen experiment")
    batch = roster.batch_id
    identity = batch.removeprefix("pool-")
    slots = tuple((case, arm, 1) for case in manifest["cases"] for arm in manifest["arms"])
    return Experiment(manifest, "sha256:" + identity, batch, stage_routes(stage), slots,
                      BatchPolicy(batch, identity, bank.pins(stage_protocol(stage))[0]))


__all__ = ["StageRoster", "ACTION_PROTOCOL", "ALL_STAGES", "EXPERIMENT", "FRONTIER_CAPS_MICROUSD",
           "FRONTIER_EXPERIMENT", "FRONTIER_PANELS", "FRONTIER_STAGES", "GLM53_FLASH_CAP_MICROUSD",
           "GLM53_FLASH_EXPERIMENT", "GLM53_FLASH_RECOVERY_CAP_MICROUSD", "GLM53_FLASH_RECOVERY_STAGES", "GLM53_FLASH_RECOVERY_TABLE", "GLM53_FLASH_P10_RETRY_SLOTS", "GLM53_FLASH_RETRY_STAGES", "GLM53_FLASH_RETRY_TABLE", "GLM53_FLASH_STAGES", "GLM53_FLASH_TABLE", "NAMED_STAGES", "OFF_CANARY_SLOTS", "OFF_EXPERIMENT",
           "OFF_PANELS", "OFF_STAGES", "PICK_ROUTES", "PICK_STAGES", "PRO_PICK_STAGES", "PRO_PICK_TABLE", "RERUN_PANELS", "RETIRED_STAGES", "SCHEMA", "SERVING_EXPERIMENT", "SERVING_P10_EXPERIMENT", "SERVING_P10_STAGES", "SERVING_P10_TABLE", "SERVING_P8_EXPERIMENT", "SERVING_P8_STAGES", "SERVING_P8_TABLE", "SERVING_STAGES", "SERVING_TABLE", "SOL_CAPS_MICROUSD", "SOL_MANIFEST_FIELDS",
           "GLM53_FLASH_SERIAL_STAGES", "SOL_PANELS", "SOL_STAGE_ROUTES", "SOL_STAGES", "SOLO_CANARY_SLOTS", "SOLO_CAP_MICROUSD", "SOLO_OFF_STAGES", "SOLO_STAGE_CAPS_MICROUSD",
           "SOLO_STAGES", "SOLO_STAGES_TABLE", "STAGES", "TEACHER_EXPERIMENT",
           "TEACHER_STAGES", "V2_STAGES", "CAPPED_SLOT_MICROUSD", "CAPPED_STAGES", "batch_id", "canary_size", "load",
           "plan", "protocol_stage", "reasoning_off_stage", "slot_cap", "stage_arms", "stage_caps", "stage_models",
           "stage_protocol", "stage_reasoning_off", "stage_roster", "stage_routes", "stage_units"]
