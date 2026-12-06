"""Standing-pool admission using the finalized epoch, approved route and original miner grant."""

from __future__ import annotations

from contextlib import nullcontext
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime

from lab_arena import chain
from lab_arena.collection_intake import CollectionIntake, INKLING_SMALL
from lab_arena.collection_pool import LIVE_RESEARCH_GRANT_HASHES
from lab_arena.collection_prices import CatalogError, endpoint_prices
from lab_arena.collection_rewards import emission_valuation


def verified_funding_boundary(graph, cutover):
    """Return the finalized head that proves this funding boundary and its epoch."""
    snapshot = chain.finalized_epoch_snapshot(graph, batch_storage=True)
    epoch = snapshot.settlement_epoch_id(cutover)
    block = snapshot.last_epoch_block
    # The scheduler was read at this finalized head. Use its known height
    # to verify the boundary is finalized without fetching another head.
    head = chain.BlockRef(number=snapshot.current_block, hash=snapshot.block_hash)
    anchor = graph.finalized_block_hash(block, head=head)
    return head, (epoch, block, anchor)


def funding_boundary(graph, cutover):
    return verified_funding_boundary(graph, cutover)[1]


def prepare_epoch(graph, cutover, database, directory_lock, *, value=emission_valuation):
    epoch, block, anchor = funding_boundary(graph, cutover)
    return register_epoch(database, directory_lock, epoch, block, anchor, lambda n: value(graph, n))


def register_epoch(database, directory_lock, epoch, block, anchor, valuation_at):
    params = {"p_epoch": epoch, "p_boundary": block, "p_hash": anchor}

    def refresh(valuation):
        return database.rpc(
            "collection_epoch_capacity_v1", dict(params, p_valuation=valuation)
        )

    if refresh(None) is not True:
        # Parallel lanes on this host use a single fresh oracle observation.
        with directory_lock():
            if refresh(None) is not True and refresh(valuation_at(block)) is not True:
                raise ValueError("standing epoch has no measured funding capacity")
    return epoch


class HeldRoute(Exception):
    def __init__(self, model, cause):
        super().__init__("collection route in backoff")
        self.model = model
        self.cause = cause


def retry_after_seconds(header):
    if not isinstance(header, str) or len(header) > 128:
        return 0
    try:
        seconds = (
            int(header)
            if header.isascii() and header.isdecimal()
            else int(
                (
                    parsedate_to_datetime(header) - datetime.now(timezone.utc)
                ).total_seconds()
            )
            + 1
        )
    except (ValueError, TypeError, OverflowError):
        return 0
    return min(86400, max(0, seconds))


class GovernedIntake(CollectionIntake):
    _credential_reader = "working_credential"

    def __init__(self, database, credentials, epoch, routes, current_epoch, *, admission_lock=nullcontext, preview_lock=None, before_claim=None, research_registration=None, independent_research=False, required_research_tariff=None, vault_gate=None):
        super().__init__(database, credentials, "live")
        self.epoch = epoch
        self.routes = routes
        self.current_epoch = current_epoch
        self.admission_lock = admission_lock
        self.preview_lock = preview_lock if preview_lock is not None else admission_lock
        self.before_claim = before_claim
        self.vault_gate = vault_gate
        self.research_registration = research_registration
        self.independent_research = independent_research
        self.required_research_tariff = required_research_tariff

    def _refresh_research_provider_room(self):
        """Refresh an expired provider observation without a paid lease or provider call."""
        from lab_arena import collection_vault
        from lab_arena.lead_orders.vault_client import VaultUnavailable
        from lead_order_vault import trust

        for registration in self._rpc("research_credit_due"):
            try:
                checked = collection_vault.client().check(
                    **registration["sealed"], standing_consent=registration["consent"], standing_paid=True,
                )
            except (VaultUnavailable, trust.TrustError, ValueError):
                continue
            if (checked.get("miner_hotkey") != registration["consent"]["hotkey"]
                    or checked.get("provider") != registration["sealed"]["provider"]):
                continue
            if checked.get("status") == "invalid":
                # A verified provider denial supersedes a recent positive grant balance.
                proof = {"provider_denied": True}
            elif (checked.get("status") == "valid" and checked.get("standing_fingerprint") == registration["fingerprint"]
                  and checked.get("standing_protocol") == "native-reservation-v1"):
                proof = collection_vault.research_credit_proof(checked, registration["consent"])
            else:
                continue
            if proof:
                self._rpc("research_credit_observed", key=registration["key_id"],
                          checked=registration["checked"], proof=proof)

    def _lease(self, token, expected_model, *, registry_settings=None, route_parent=None, **params):
        if not params["batch"].startswith("pool-"):
            raise ValueError("governor only admits standing collection")
        routes = {m: self.routes[m] for m in set(params["models"])}
        if params["terms_hash"] in LIVE_RESEARCH_GRANT_HASHES:
            routes["_research_registration"] = self.research_registration
            if self.independent_research:
                self._refresh_research_provider_room()
                routes["_research_payer_selection"] = "signed-provider-grants-v1"
                if self.required_research_tariff:
                    routes["_required_research_tariff"] = self.required_research_tariff
        if registry_settings is not None:
            routes["_registry_settings_sha256"] = registry_settings
        if route_parent is not None:
            routes = {**routes, "_standing_route_parent": route_parent}
        # Admission is already serialized by the database. Queue same-host
        # claimants outside its connection pool so paid replies can still settle.
        lock = self.preview_lock if expected_model is None else self.admission_lock
        with lock():
            if expected_model is not None:
                if self.current_epoch() != self.epoch:
                    return None
                if self.before_claim:
                    self.before_claim()
            job = self._rpc(
                "governed_claim",
                **params,
                expected_model=expected_model,
                epoch=self.epoch,
                routes=routes,
            )
        if expected_model is None or not job:
            return job
        return dict(job, lease_token=token)

    def prices(self, model):
        # Don't buy the control after the optional teacher loses permission.
        # Attribute that hold to Small, never to Flash in unrelated programs.
        if INKLING_SMALL in self.routes and model != INKLING_SMALL:
            self._route_prices(INKLING_SMALL)
        return self._route_prices(model)

    def _route_prices(self, model):
        try:
            return endpoint_prices(self.routes, models=[model])
        except CatalogError as exc:
            # With no preflight, there is no provider POST or ambiguous lease.
            self._rpc(
                "route_backoff",
                model=model,
                route=self.routes[model],
                wait=retry_after_seconds(exc.retry_after),
            )
            raise HeldRoute(model, exc) from exc

    def respect_retry_after(self, model, header):
        seconds = retry_after_seconds(header)
        if seconds > 0:
            self._rpc(
                "route_backoff",
                model=model,
                route=self.routes[model],
                wait=seconds,
            )
