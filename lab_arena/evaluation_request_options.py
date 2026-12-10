"""Optional OpenRouter chat fields on an evaluation roster's requests.

A roster opts in by building its frozen requests with ``with_options``, for
example ``with_options(request, REASONING_OFF)``. The gateway authorizes each
evaluation request only when its exact bytes hash to one of its roster's
frozen requests, so an option reaches a miner's key only through a roster
that built it in. The same request with an option added under any other
roster fails that hash check before anything is reserved.

The vault then admits the option only within the bounds of
``lead_order_vault.vault.check_evaluation_body``, which this module runs on
the finished request, so a roster that the vault would refuse fails here
instead of at dispatch. A roster that sets no options keeps byte-identical
requests, request hashes, batch ids and protocol hashes.
"""

from copy import deepcopy
from typing import Any, Dict, Mapping, Optional

from lab_arena.ranked_campaign import wire_bytes
from lead_order_vault.vault import EVALUATION_BODY_ERRORS, EVALUATION_OPTIONAL_FIELDS, check_evaluation_body

REASONING_OFF: Mapping[str, Any] = {"reasoning": {"enabled": False}}


def with_options(request: Mapping[str, Any], options: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """Return ``request`` with the roster's options added, checked as the vault checks it."""

    if not options:
        return deepcopy(dict(request))
    # Options never supply or replace a required field such as max_tokens or
    # provider, and never replace a field the roster already set.
    if (
        not isinstance(options, Mapping)
        or set(options) - EVALUATION_OPTIONAL_FIELDS
        or set(options) & set(request)
    ):
        raise ValueError("evaluation_request_options_invalid")
    reasoning = options.get("reasoning")
    if isinstance(reasoning, Mapping) and reasoning.get("exclude") is True:
        # Capture keeps full reasoning traces, so a roster may not hide them.
        raise ValueError("evaluation_request_options_hide_reasoning")
    combined = {**deepcopy(dict(request)), **deepcopy(dict(options))}
    # The frozen wire is wire_bytes(request): its hash is what the gateway
    # authorizes, so this length is the one the vault will see.
    try:
        check_evaluation_body(combined, len(wire_bytes(combined)))
    except EVALUATION_BODY_ERRORS as exc:
        raise ValueError("evaluation_request_options_invalid") from exc
    return combined
