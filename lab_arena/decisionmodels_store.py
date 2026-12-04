"""Durable Arena RPCs for Decision Models enrollment state."""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Sequence

from lab_arena import store
from lab_arena.store import StoreTransport


FUNCTION_SIGNATURES: Dict[str, Sequence[tuple[str, str]]] = {
    "collection_decisionmodels_register_v1": (
        ("p_submission_id", "uuid"), ("p_hotkey", "text"), ("p_provider", "text"),
        ("p_model", "text"), ("p_region", "text"), ("p_task_scope", "text"),
        ("p_consent", "jsonb"), ("p_consent_sha256", "text"), ("p_envelope", "text"),
        ("p_spend_limit_microusd", "bigint"),
    ),
    "collection_decisionmodels_revoke_v1": (("p_submission_id", "uuid"), ("p_hotkey", "text")),
    "collection_decisionmodels_statement_v1": (("p_hotkey", "text"),),
}


def register_rpc_signatures() -> None:
    for name, signature in FUNCTION_SIGNATURES.items():
        existing = store.FUNCTION_SIGNATURES.get(name)
        if existing is None:
            store.FUNCTION_SIGNATURES[name] = signature
        elif tuple(existing) != tuple(signature):
            raise RuntimeError("Decision Models RPC signature conflicts: %s" % name)


class DecisionModelsStore:
    def __init__(self, transport: StoreTransport) -> None:
        register_rpc_signatures()
        self._transport = transport

    def register(self, enrollment: Mapping[str, Any]) -> Dict[str, Any]:
        return self._transport.rpc("collection_decisionmodels_register_v1", {
            "p_submission_id": enrollment["submission_id"],
            "p_hotkey": enrollment["miner_hotkey"],
            "p_provider": enrollment["provider"],
            "p_model": enrollment["model"],
            "p_region": enrollment["region"],
            "p_task_scope": enrollment["task_scope"],
            "p_consent": enrollment["consent"],
            "p_consent_sha256": enrollment["consent_sha256"],
            "p_envelope": enrollment["envelope"],
            "p_spend_limit_microusd": int(enrollment["spend_limit_microusd"]),
        })

    def revoke(self, *, submission_id: str, hotkey: str) -> Dict[str, Any]:
        return self._transport.rpc("collection_decisionmodels_revoke_v1", {
            "p_submission_id": submission_id, "p_hotkey": hotkey,
        })

    def statement(self, hotkey: str) -> List[Dict[str, Any]]:
        return list(self._transport.rpc("collection_decisionmodels_statement_v1", {"p_hotkey": hotkey}) or [])


__all__ = ["DecisionModelsStore", "FUNCTION_SIGNATURES", "register_rpc_signatures"]
