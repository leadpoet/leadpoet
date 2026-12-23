"""Run one P-panel unit against an injected provider callback, and rebuild its next request.

`run_case` is the worker's loop and `replay` re-runs it from the stored provider exchanges;
`wire_hash` is the gateway's check of the next request before a miner key pays for it. All three
drive the same pinned engine (`p_panel_cases.advance`), so they cannot drift apart. Each takes the
action protocol ("v1" by default); a stage's protocol comes from `collection_p_panel_spec`.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
import json
import math
import time
from typing import Any

from lab_arena import p_panel_cases as cases
from lab_arena import ranked_campaign
from lab_arena.ranked_campaign import MINI, SONNET, digest

SCHEMA = "collection.p-panel-result.v1"
MODELS = (SONNET, MINI)
ROUTES = {model: ranked_campaign.ALL_ROUTES[model] for model in MODELS}
MAX_OUTPUT_TOKENS = 8192
# The ranked rosters' reviewed per-run caps. At $2.00, a long Sonnet run's next reservation stopped
# fitting near reply 50, so the cap, not the 64-reply limit, would have ended it.
CAPS_MICROUSD = {model: ranked_campaign.CAPS_MICROUSD[model] for model in MODELS}
# The open-teacher ceiling read runs the six open teachers in the three pairs the GTM workflow
# evaluation already pins, so each keeps its reviewed route map and revision. Caps are the ranked
# per-run caps, as for the two gap-read arms.
TEACHER_PAIRS = {
    "qwen_deepseek": ranked_campaign.GTM_OPEN27B_MODELS,
    "kimi_mistral": ranked_campaign.GTM_KIMI_MISTRAL_MODELS,
    "nemotron_flash": ranked_campaign.GTM_NEMOTRON_FLASH_MODELS,
}
# Claude Opus 5.5 on heldout-P8, contact-P9 and contact-P10 (Poet-26B docs/component-gap-read.md,
# December 14, amended by Poet PR 569): Stage 1 settings, on Opus's ranked route. The spec runs
# GPT-6.2 Sol only on an endpoint that passes the lane's strict zero-retention filter; on
# 2026-12-13 every Sol endpoint reported safety retention. Each stage sets its own slot cap
# (collection_p_panel_spec.FRONTIER_CAPS_MICROUSD).
FRONTIER_MODELS = (ranked_campaign.OPUS,)
# GPT-6.2 Sol on its own three evaluation-only rosters (collection_p_panel_spec.SOL_STAGES), on its
# ranked route, under the named safety-retention allowance (collection_prices.SAFETY_RETENTION_ROSTERS).
SOL_MODELS = (ranked_campaign.SOL,)
# Every model a P-panel roster may run. One request shape and one loop serve them all.
ROSTER_MODELS = MODELS + tuple(model for pair in TEACHER_PAIRS.values() for model in pair)
ROSTER_ROUTES = {model: ranked_campaign.ALL_ROUTES[model] for model in ROSTER_MODELS}
ROSTER_CAPS_MICROUSD = {model: ranked_campaign.CAPS_MICROUSD[model] for model in ROSTER_MODELS}
# Every model a default-reasoning P-panel request may name: the roster models, the frontier arm and
# Sol. Opus and Sol run only on their own named stages (the gateway checks the stage).
# DeepSeek V4.1 Flash 1214 (Poet PR 688) runs on its own named stages only, in two settings: provider
# default and reasoning off (effort "none", REASONING_OFF_OPTIONS). Poet PRs 724 and 725 pick its route by
# parallel canaries on nine routes (ranked_campaign.P_PANEL_FLASH_1214_PICK_ROUTES); each stage names its own
# route. The Cloudflare, parasail/fp8 and crusoe/fp8 stages before them are retired
# (collection_p_panel_spec.RETIRED_STAGES).
FLASH_1214_MODELS = (ranked_campaign.DEEPSEEK_V41_FLASH_1214,)
# The open-serving contact-P9 screen (Poet card open-serving-p9-screen-2026-12-16) adds GLM 5.4 and MiniMax M3 at
# provider-default reasoning, each on its own named stage only (ranked_campaign.P_PANEL_SERVING_ROUTES). Kimi K3.1
# Pro and DeepSeek V4 Pro are already roster models and keep their ranked routes. GLM 5.3 Flash (card
# glm-contact-headroom) joins them on near-ai/fp8, on its own contact-P9 and contact-P10 stages only.
SERVING_MODELS = tuple(ranked_campaign.P_PANEL_SERVING_ROUTES)
DEFAULT_MODELS = ROSTER_MODELS + FRONTIER_MODELS + SOL_MODELS + FLASH_1214_MODELS + SERVING_MODELS
# A P-panel request's route where it differs from the model's ranked route: GPT-6.2 Sol's P-panel requests
# name "openai" (December 15, Gavin), its azure route having stalled; Sol's ranked lanes keep azure.
DEFAULT_ROUTE_OVERRIDES = dict(ranked_campaign.P_PANEL_SOL_OPENAI_ROUTES)
DEFAULT_ROUTES = {model: DEFAULT_ROUTE_OVERRIDES.get(model, ranked_campaign.provider_policy(model)["only"][0])
                  for model in DEFAULT_MODELS}
# The reasoning-off open-teacher read on contact-P9 and contact-P10 (Poet-26B docs/component-gap-read.md,
# December 13, amended by Poet PR 563). Each pair's frozen requests switch reasoning off explicitly
# (evaluation_request_options.REASONING_OFF). Kimi runs on baseten/fp8, its standing route since
# migration 947; every other teacher keeps its migration 929 route. Each slot may spend at most
# 0.15 USD of provider charges (Poet PR 569; it was 0.05, below Kimi's one-call reservation of
# 8,192 tokens at its 10 USD/M ceiling); a run the cap ends is unfunded and counts as a failure.
OFF_TEACHER_PAIRS = dict(zip(("pro_kimi", "qwen_flash", "mistral_nemotron"), ranked_campaign.P_PANEL_OFF_PAIRS))
OFF_MODELS = tuple(model for pair in OFF_TEACHER_PAIRS.values() for model in pair) + FLASH_1214_MODELS
# The one route each model's reasoning-off requests name now. Kimi K3.1 Pro runs reasoning off alone on
# deepinfra/bf16 (wave 1, roster B, Poet PR 687): the pair stage's baseten/fp8 lacks structured output, so
# pro_kimi_p9p10_off keeps that frozen route in its manifest and its Kimi slots are no longer bound.
OFF_ROUTES = (dict(ranked_campaign.P_PANEL_OFF_ROUTES) | ranked_campaign.P_PANEL_KIMI_ROUTES
              | ranked_campaign.P_PANEL_FLASH_1214_ROUTES)
# Routes earlier rosters froze and no request names any more, by (model, reasoning off). A report
# replays those rosters' stored rows on them; the gateway never pays a request on them.
RETIRED_ROUTES = {
    (ranked_campaign.DEEPSEEK_V41_FLASH_1214, False): ("cloudflare", "crusoe/fp8"),
    (ranked_campaign.DEEPSEEK_V41_FLASH_1214, True): ("cloudflare", "crusoe/fp8"),
    (ranked_campaign.KIMI_K31_PRO, True): ("baseten/fp8",),
    (ranked_campaign.SOL, False): (ranked_campaign.P_PANEL_SOL_ROUTES[ranked_campaign.SOL],),
}
# Routes a request may name besides route(model, reasoning_off), each only on a stage that froze it, by
# (model, reasoning off): Flash 1214's other eight candidates (Poet PRs 724 and 725). The gateway pays requests on these.
_FLASH_PICK = tuple(routes[ranked_campaign.DEEPSEEK_V41_FLASH_1214]
                    for routes in ranked_campaign.P_PANEL_FLASH_1214_PICK_ROUTES[1:])
EXTRA_LIVE_ROUTES = {
    (ranked_campaign.DEEPSEEK_V41_FLASH_1214, False): _FLASH_PICK,
    (ranked_campaign.DEEPSEEK_V41_FLASH_1214, True): _FLASH_PICK,
    # V4 Pro's four serving re-pilot routes, provider-default reasoning only, each with its own ceiling.
    (ranked_campaign.DEEPSEEK_V4_PRO, False): tuple(
        routes[ranked_campaign.DEEPSEEK_V4_PRO] for routes in ranked_campaign.P_PANEL_PRO_SERVING_PICK_ROUTES),
    # GLM 5.3 Flash's fallback route (card glm-contact-headroom), provider-default reasoning only, with its own ceiling.
    (ranked_campaign.GLM_53_FLASH, False): tuple(ranked_campaign.P_PANEL_GLM53_FLASH_FALLBACK_ROUTES.values()),
}
# The off switch each model's frozen requests carry. Flash 1214's card switches it off with effort "none".
REASONING_OFF_OPTIONS = {ranked_campaign.DEEPSEEK_V41_FLASH_1214: {"reasoning": {"effort": "none"}}}
OFF_CAP_MICROUSD = 150_000
SECONDS_PER_UNIT = 1800
# A run that stops for any of these is graded on the world as it stands, with no final answer.
GRADED_ENDS = ("answered", "invalid_actions", "step_limit", "output_limit", "time_limit")


class PPanelCampaignError(RuntimeError):
    pass


def provider_policy(model: str, reasoning_off: bool = False, frozen_route: str | None = None,
                    recorded_max_price: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """The provider block of a request. `frozen_route` is the route the request's stage froze: a live
    candidate (EXTRA_LIVE_ROUTES), or a retired roster's route when its rows replay.

    `recorded_max_price` is the ceiling a stored unit's own grade recorded when it was sent (replay only);
    see `_recorded_ceiling`."""
    if model not in (OFF_MODELS if reasoning_off else DEFAULT_MODELS):
        raise PPanelCampaignError("model outside the P-panel roster")
    policy = ranked_campaign.provider_policy(model)
    if reasoning_off:
        policy["only"] = [OFF_ROUTES[model]]
    else:
        policy["only"] = [DEFAULT_ROUTES[model]]
    if frozen_route is not None and frozen_route != policy["only"][0]:
        if frozen_route not in (EXTRA_LIVE_ROUTES.get((model, reasoning_off), ())
                                + RETIRED_ROUTES.get((model, reasoning_off), ())):
            raise PPanelCampaignError("route outside the P-panel roster")
        policy["only"] = [frozen_route]
        policy["max_price"] = ranked_campaign.max_price(model, frozen_route)
    if recorded_max_price is not None:
        policy["max_price"] = _recorded_ceiling(recorded_max_price, policy["max_price"])
    return policy


def _recorded_ceiling(recorded: Mapping[str, Any], current: Mapping[str, Any]) -> dict[str, Any]:
    """The max_price a stored unit was sent with, for its replay.

    max_price is part of every request body, so a route's ceiling that changes after units were sent
    (inceptron/fp8's GLM 5.3 Flash prompt price, 0.15 then 0.16 on December 18) would otherwise make each
    earlier unit's replay differ from its original exchange. The replay rebuilds each request with the
    ceiling the unit's own grade recorded, and every request digest is still checked. A recorded ceiling
    has the current one's fields and is never above it, so an artifact cannot claim a dearer route. A future
    ceiling cut below what units were sent with makes their replay refuse; such a cut needs a reviewed record of
    the route's past maximum here, not only a lower ROUTE_PRICE_LIMITS entry.
    """
    if (not isinstance(recorded, Mapping) or set(recorded) != set(current)
            or any(type(value) not in (int, float) or not math.isfinite(value)
                   or not 0 <= value <= current[key] for key, value in recorded.items())):
        raise PPanelCampaignError("recorded price ceiling outside the route's reviewed ceiling")
    return dict(recorded)


def route(model: str, reasoning_off: bool = False) -> str:
    """The one route a P-panel request of this model may use."""
    routes = OFF_ROUTES if reasoning_off else DEFAULT_ROUTES
    if model not in routes:
        raise PPanelCampaignError("model outside the P-panel roster")
    return routes[model]


def live_routes(model: str, reasoning_off: bool = False) -> tuple[str, ...]:
    """Every route the gateway pays a request of this model on, each only on a stage that froze it."""
    return (route(model, reasoning_off),) + EXTRA_LIVE_ROUTES.get((model, reasoning_off), ())


def build_request(unit: str, model: str, opening: Mapping[str, Any], protocol: str = "v1",
                  reasoning_off: bool = False, frozen_route: str | None = None, *,
                  recorded_max_price: Mapping[str, Any] | None = None) -> dict[str, Any]:
    registered = cases.case(unit, protocol)
    messages, response_format = opening.get("messages"), opening.get("response_format")
    # Reasoning off runs under action protocol v1, except Flash 1214's heldout-P8 stage (v2). The gateway
    # binds a reasoning-off request only to a stage that runs this model, unit and protocol.
    if (type(reasoning_off) is not bool
            or (reasoning_off and protocol != "v1" and model not in FLASH_1214_MODELS)):
        raise PPanelCampaignError("reasoning-off P-panel requests use action protocol v1")
    if (model not in (OFF_MODELS if reasoning_off else DEFAULT_MODELS)
            or opening.get("state") != "open" or not isinstance(messages, list)
            or len(messages) % 2 or not 2 <= len(messages) <= 2 * cases.MAX_TURNS
            or digest(messages[:2]) != registered["initial_messages_sha256"]
            or digest(response_format) != registered["action_schema_sha256"]):
        raise PPanelCampaignError("P-panel request differs from the registered unit")
    for index, message in enumerate(messages):
        expected = ("system", "user")[index] if index < 2 else ("assistant" if index % 2 == 0 else "user")
        if set(message) != {"role", "content"} or message["role"] != expected or not isinstance(message["content"], str):
            raise PPanelCampaignError("invalid P-panel turn")
    request = {"model": model, "messages": messages, "response_format": response_format,
               "max_tokens": MAX_OUTPUT_TOKENS,
               "provider": provider_policy(model, reasoning_off, frozen_route, recorded_max_price),
               "usage": {"include": True}}
    if not reasoning_off:
        return request
    from lab_arena.evaluation_request_options import REASONING_OFF, with_options
    return with_options(request, REASONING_OFF_OPTIONS.get(model, REASONING_OFF))


def wire_hash(root, unit: str, model: str, history: list[str], protocol: str = "v1",
              reasoning_off: bool = False, frozen_route: str | None = None) -> str:
    """The digest of the only request that may follow `history`; refuses once the unit has ended."""
    opening = cases.advance(root, unit, history, protocol=protocol)
    if opening["state"] != "open":
        raise ValueError("p_panel_evaluation_already_terminal")
    return digest(build_request(unit, model, opening, protocol, reasoning_off, frozen_route))


def reasoning_trace(reply: Mapping[str, Any]) -> dict[str, Any]:
    """Whether one provider reply shows reasoning: any reasoning text, and its reported reasoning tokens.

    Only the fact is kept, never the text. `reasoning_tokens` is None when the provider reports none.
    """
    text = False
    choices = reply.get("choices") if isinstance(reply, Mapping) else None
    for choice in choices if isinstance(choices, list) else ():
        message = choice.get("message") if isinstance(choice, Mapping) else None
        if not isinstance(message, Mapping):
            continue
        for key in ("reasoning", "reasoning_content"):
            value = message.get(key)
            if isinstance(value, str) and value.strip():
                text = True
        for detail in message.get("reasoning_details") or ():
            if isinstance(detail, Mapping) and any(
                    isinstance(detail.get(key), str) and detail[key].strip() for key in ("text", "summary", "data")):
                text = True
    usage = reply.get("usage") if isinstance(reply, Mapping) else None
    details = usage.get("completion_tokens_details") if isinstance(usage, Mapping) else None
    tokens = details.get("reasoning_tokens") if isinstance(details, Mapping) else None
    return {"reasoning_text": text, "reasoning_tokens": tokens if type(tokens) is int else None}


def run_case(root, unit: str, model: str, provider_call: Callable[[Mapping[str, Any]], Mapping[str, Any]],
             *, seconds: float = SECONDS_PER_UNIT, clock: Callable[[], float] = time.monotonic,
             protocol: str = "v1", reasoning_off: bool = False,
             frozen_route: str | None = None) -> dict[str, Any]:
    """The worker loop. Operational failures raise; every model-caused end is graded."""
    return _run_case(root, unit, model, provider_call, seconds, clock, protocol, reasoning_off,
                     frozen_route, cases.advance)


def _run_case(root, unit, model, provider_call, seconds, clock, protocol, reasoning_off, frozen_route, advance,
              recorded_max_price=None):
    if model not in (OFF_MODELS if reasoning_off else DEFAULT_MODELS) or not callable(provider_call):
        raise PPanelCampaignError("unsupported model or provider callback")
    started = clock()
    contents: list[str] = []
    counts = {"requests": 0, "input_tokens": 0, "output_tokens": 0, "reasoning_tokens": 0}
    wire_sha256: list[str] = []
    end = None
    while True:
        opening = advance(root, unit, contents, protocol=protocol)
        if opening["state"] != "open":
            break
        if clock() - started >= seconds:
            end = "time_limit"
            break
        request = build_request(unit, model, opening, protocol, reasoning_off, frozen_route,
                                recorded_max_price=recorded_max_price)
        wire_sha256.append(digest(request))
        reply = provider_call(json.loads(json.dumps(request)))
        if not isinstance(reply, Mapping) or reply.get("model") not in (model, ranked_campaign.REVISIONS[model]):
            raise PPanelCampaignError("provider returned a different model or fallback")
        choices = reply.get("choices")
        usage = reply.get("usage")
        if (not isinstance(choices, list) or len(choices) != 1 or not isinstance(usage, Mapping)
                or type(usage.get("prompt_tokens")) is not int or type(usage.get("completion_tokens")) is not int):
            raise PPanelCampaignError("provider reply without one choice and token usage")
        counts["requests"] += 1
        counts["input_tokens"] += usage["prompt_tokens"]
        counts["output_tokens"] += usage["completion_tokens"]
        details = usage.get("completion_tokens_details")
        if isinstance(details, Mapping) and type(details.get("reasoning_tokens")) is int:
            counts["reasoning_tokens"] += details["reasoning_tokens"]
        message = choices[0].get("message") if isinstance(choices[0], Mapping) else None
        if choices[0].get("finish_reason") != "stop" or not isinstance(message, Mapping) \
                or not isinstance(message.get("content"), str):
            end = "output_limit"
            break
        # Only the visible content is executed and sent back; reasoning never re-enters the transcript.
        contents.append(message["content"])
    if end is not None:
        opening = advance(root, unit, contents, end=end, protocol=protocol)
    if opening["finish"] not in GRADED_ENDS:
        raise PPanelCampaignError("P-panel unit ended outside the graded finishes")
    registered = cases.case(unit, protocol)
    cases_sha256, engine_sha256 = cases.pins(protocol)
    # A clear-desk run is scored by its card, so it keeps the reference row the card's tool reads.
    reference = ({"reference_row": {**opening["reference_row"], "reference": model, "draw": 1}}
                 if "reference_row" in opening else {})
    return {"schema": SCHEMA, "unit": unit, "scenario_id": cases.scenario_id(unit), "model": model,
            "model_revision": ranked_campaign.REVISIONS[model], "finish": opening["finish"],
            "turns": opening["turns"], "passed": opening["passed"], "score": opening["score"],
            "hard_fail": opening["hard_fail"], "verdict": opening["verdict"],
            "tool_call_counts": opening["tool_call_counts"], "counts": counts, "wire_sha256": wire_sha256,
            "seconds": round(clock() - started, 6), "evaluation_only": True, "training_export": False,
            "provider": provider_policy(model, reasoning_off, frozen_route, recorded_max_price),
            "settings": {"max_turns": cases.MAX_TURNS, "max_output_tokens": MAX_OUTPUT_TOKENS,
                         "seconds_per_unit": seconds, "temperature": "provider default",
                         "reasoning": "off" if reasoning_off else "provider default"},
            "provenance": {"harness_commit": cases.harness_commit(protocol), "cases_sha256": cases_sha256,
                           "engine_sha256": engine_sha256, "task_sha256": registered["task_sha256"],
                           "initial_messages_sha256": registered["initial_messages_sha256"],
                           "action_schema_sha256": registered["action_schema_sha256"]},
            **reference}


def replay(root, unit: str, model: str, exchanges: list[Mapping[str, Any]], *, seconds: float = SECONDS_PER_UNIT,
           recorded_finish: str | None = None, protocol: str = "v1",
           reasoning_off: bool = False, frozen_route: str | None = None,
           recorded_max_price: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Re-run the unit from its stored exchanges; the stored grade is never trusted.

    `recorded_finish` carries a time limit, the one end that depends on the clock rather than the
    transcript: the replay stops where the original stopped. `recorded_max_price` is the ceiling the unit
    was sent with (`_recorded_ceiling`); without it the route's current ceiling is used.
    """
    remaining = iter(exchanges)
    seen: set[str] = set()
    index = 0

    def original(body):
        nonlocal index
        record = next(remaining, None)
        if record is None:
            raise PPanelCampaignError("replay needs more exchanges than were stored")
        if (record.get("id") != f"eval-{index}" or record.get("request_sha256") != digest(body)
                or not record.get("generation_id") or record["generation_id"] in seen):
            raise PPanelCampaignError("replay differs from the original provider exchange")
        seen.add(record["generation_id"])
        index += 1
        return json.loads(record["response"])

    if recorded_finish == "time_limit":
        ticks = iter([0.0] * (len(exchanges) + 1) + [float("inf")] * 2)
        clock = lambda: next(ticks)  # noqa: E731
    else:
        clock = lambda: 0.0  # noqa: E731
    # Reuse imports only inside this one replay. Rebuild every turn from
    # its complete history with the original route and reasoning settings.
    with cases.replay_session(root, protocol) as advance:
        grade = _run_case(root, unit, model, original, seconds, clock, protocol, reasoning_off,
                          frozen_route, advance, recorded_max_price)
    if next(remaining, None) is not None or grade["counts"]["requests"] != len(exchanges):
        raise PPanelCampaignError("replay did not consume every stored exchange")
    return grade


__all__ = ["CAPS_MICROUSD", "DEFAULT_MODELS", "DEFAULT_ROUTE_OVERRIDES", "DEFAULT_ROUTES", "EXTRA_LIVE_ROUTES", "FLASH_1214_MODELS", "FRONTIER_MODELS", "GRADED_ENDS", "MAX_OUTPUT_TOKENS", "MODELS", "OFF_CAP_MICROUSD", "OFF_MODELS",
           "OFF_ROUTES", "OFF_TEACHER_PAIRS", "PPanelCampaignError", "REASONING_OFF_OPTIONS", "RETIRED_ROUTES", "ROSTER_CAPS_MICROUSD", "ROSTER_MODELS",
           "ROSTER_ROUTES", "ROUTES", "SCHEMA", "SECONDS_PER_UNIT", "SERVING_MODELS", "SOL_MODELS", "TEACHER_PAIRS", "build_request",
           "live_routes", "provider_policy", "reasoning_trace", "replay", "route", "run_case", "wire_hash"]
