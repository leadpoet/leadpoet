"""Read-only inventory of frozen P-panel route coverage."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from lab_arena import collection_p_panel_spec as p_spec
from lab_arena import collection_p_panel_worker as p_worker
from lab_arena import ranked_campaign as ranked


# Eight requested models have an exact ranked-campaign identity. The two
# requested labels without one are intentionally labels only; this inventory
# must not guess a provider model ID.
REQUESTED_MODELS = (
    ("Inkling Mini", ranked.MINI),
    ("Inkling Small", ranked.INKLING_SMALL),
    ("Anthropic Opus", ranked.OPUS),
    ("Anthropic Sonnet", ranked.SONNET),
    ("Anthropic Haiku", None),
    ("OpenAI Sol", ranked.SOL),
    ("OpenAI Terra", None),
    ("OpenAI Luna", ranked.LUNA),
    ("DeepSeek Flash 1214", ranked.DEEPSEEK_V41_FLASH_1214),
    ("Kimi Pro", ranked.KIMI_K31_PRO),
)


def _selected_ids(selected: Iterable[str] | None) -> frozenset[str] | None:
    if selected is None:
        return None
    if isinstance(selected, (str, bytes)):
        raise TypeError("selected must be an iterable of batch IDs or None")
    try:
        values = frozenset(selected)
    except TypeError as exc:
        raise TypeError("selected must be an iterable of batch IDs or None") from exc
    if any(not isinstance(value, str) for value in values):
        raise TypeError("selected must contain only batch IDs")
    return values


def _model_report(rows: list[tuple[str, str]], selected: frozenset[str] | None) -> dict[str, Any]:
    candidate_batches = {batch for batch, _route in rows}
    candidate_routes = {route for _batch, route in rows}
    if selected is None:
        selected_batches = None
        selected_routes = None
        gap = None
        alternatives = sorted(candidate_routes)
    else:
        selected_batches = candidate_batches & selected
        selected_routes = {route for batch, route in rows if batch in selected}
        gap = len(candidate_batches - selected_batches)
        alternatives = sorted(candidate_routes - selected_routes)
    return {
        "candidate_batch_count": len(candidate_batches),
        "candidate_routes": sorted(candidate_routes),
        "worker_selected_batch_count": (None if selected_batches is None else len(selected_batches)),
        "worker_selected_routes": (None if selected_routes is None else sorted(selected_routes)),
        "gap_batch_count": gap,
        # Inventory only: these are known frozen alternatives, not health claims.
        "known_route_alternatives": alternatives,
    }


def route_coverage(selected: Iterable[str] | None = None) -> dict[str, Any]:
    """Summarize supported P-panel candidates versus selected batch IDs.

    ``selected`` is a worker selection snapshot, or ``None`` when no snapshot
    was read. Ordinary non-panel batch IDs are counted separately and are not
    classified as unsupported work.
    """
    selected_ids = _selected_ids(selected)
    # Read the authoritative panel registry exactly once. It includes retired
    # batches, which lets the report distinguish non-panel work from old panel
    # identities without treating either as a provider-health result.
    registry = p_worker.stage_batches()
    rows_by_model: dict[str, list[tuple[str, str]]] = {}
    candidate_batches: set[str] = set()
    for batch, stage in registry.items():
        if not p_worker.stage_runnable(stage):
            continue
        candidate_batches.add(batch)
        for model, route in p_spec.stage_routes(stage).items():
            rows_by_model.setdefault(model, []).append((batch, route))

    # Include known requested identities even when no supported P-panel stage
    # exists for them; the two labels without a ranked identity stay in gaps.
    requested_ids = [model for _label, model in REQUESTED_MODELS if model is not None]
    for model in requested_ids:
        rows_by_model.setdefault(model, [])

    requested_gaps = [
        {"label": label} if model is None else {"label": label, "model": model}
        for label, model in REQUESTED_MODELS
        if model is None or not rows_by_model.get(model)
    ]
    registry_ids = set(registry)
    selected_panel = None if selected_ids is None else selected_ids & registry_ids
    return {
        "candidate_batch_count": len(candidate_batches),
        "worker_selected_batch_count": (
            None if selected_ids is None else len(selected_ids & candidate_batches)
        ),
        "selected_panel_registry_count": (
            None if selected_panel is None else len(selected_panel)
        ),
        "selected_outside_panel_registry_count": (
            None if selected_ids is None else len(selected_ids - registry_ids)
        ),
        "requested_model_gap_count": len(requested_gaps),
        "requested_model_gaps": requested_gaps,
        "models": {
            model: _model_report(model_rows, selected_ids)
            for model, model_rows in rows_by_model.items()
        },
    }


__all__ = ["REQUESTED_MODELS", "route_coverage"]
