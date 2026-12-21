"""Standing-pool admission using the finalized epoch, approved route and original miner grant."""

from __future__ import annotations

from contextlib import nullcontext
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import json
import sys
import time

from lab_arena import chain
from lab_arena.collection_intake import CollectionIntake, correction_pair
from lab_arena.collection_pool import LIVE_RESEARCH_GRANT_HASHES
from lab_arena.collection_prices import CatalogError, endpoint_prices
from lab_arena.collection_rewards import emission_valuation, tao_usd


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


def _reprice_boundary(block, anchor, values):
    # collection_epoch_capacity_v1 checks the exact integer product and the oracle age.
    alpha, price = values["miner_alpha_rao"], values["tao_rao_per_alpha"]
    if type(alpha) is not int or alpha <= 0 or type(price) is not int or price <= 0:
        raise ValueError("invalid stored epoch chain values")
    observed = int(time.time())
    usd, updated = tao_usd(observed)
    return dict(block=block, block_hash=anchor, miner_alpha_rao=alpha, tao_rao_per_alpha=price,
                tao_price_microusd=usd, price_updated_at=updated, observed_at=observed,
                emission_microusd=alpha * price * usd // 10**18)


def register_epoch(database, directory_lock, epoch, block, anchor, valuation_at):
    params = {"p_epoch": epoch, "p_boundary": block, "p_hash": anchor}

    def refresh(valuation):
        return database.rpc(
            "collection_epoch_capacity_v1", dict(params, p_valuation=valuation)
        )

    if refresh(None) is not True:
        # Parallel lanes on this host use a single fresh oracle observation.
        with directory_lock():
            if refresh(None) is True:
                return epoch
            # The live chain has just verified this exact boundary. Its original chain
            # values stay valid after pruning. The USD observation must always be fresh.
            values = database.rpc("collection_epoch_chain_values_v1", params)
            if values is None:
                valuation = valuation_at(block)
            else:
                valuation = _reprice_boundary(block, anchor, values)
            if refresh(valuation) is not True:
                raise ValueError("standing epoch has no measured funding capacity")
    return epoch


class HeldRoute(Exception):
    def __init__(self, model, cause, *, whole_pack=False):
        super().__init__("collection route in backoff")
        self.model = model
        self.cause = cause
        self.whole_pack = whole_pack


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

    def __init__(self, database, credentials, epoch, routes, current_epoch, *, admission_lock=nullcontext, preview_lock=None, before_claim=None, research_registration=None, independent_research=False, required_research_tariff=None, vault_gate=None, weight_gate=None):
        super().__init__(database, credentials, "live")
        self.epoch = epoch
        self.routes = routes
        self.current_epoch = current_epoch
        self.admission_lock = admission_lock
        self.preview_lock = preview_lock if preview_lock is not None else admission_lock
        self.before_claim = before_claim
        self.vault_gate = vault_gate
        # Holds new funded claims while validator weights are stale; fails open.
        self.weight_gate = weight_gate
        self.research_registration = research_registration
        self.independent_research = independent_research
        self.required_research_tariff = required_research_tariff

    def refresh_research_provider_room(self):
        """Refresh an expired provider observation without a paid lease or provider call.

        Claims call this, and so does the broker before a research Deepline call:
        a Deepline price and room reading counts for only 15 minutes.
        """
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
                self.refresh_research_provider_room()
                routes["_research_payer_selection"] = "signed-provider-grants-v1"
                if self.required_research_tariff:
                    routes["_required_research_tariff"] = self.required_research_tariff
        if registry_settings is not None:
            routes["_registry_settings_sha256"] = registry_settings
        if route_parent is not None:
            routes = {**routes, "_standing_route_parent": route_parent}

        def claim():
            return self._rpc(
                "governed_claim",
                **params,
                expected_model=expected_model,
                epoch=self.epoch,
                routes=routes,
            )

        if expected_model is None:
            with self.preview_lock():
                return claim()

        # Keep finality and the drain check inside admission. Time only the
        # native request as RPC time (it includes transport and lock waits).
        queued = time.monotonic_ns()
        sent = None
        try:
            with self.admission_lock():
                admitted = time.monotonic_ns()
                if self.current_epoch() != self.epoch:
                    return None
                if self.weight_gate is not None and self.weight_gate.paused():
                    return None
                finalized = time.monotonic_ns()
                if self.before_claim:
                    self.before_claim()
                sent = time.monotonic_ns()
                job = claim()
        finally:
            if sent is not None:
                # No identifiers or payloads. Never mask an ambiguous outcome.
                try:
                    event = {"event": "collection_funded_admission",
                             "queue_ms": (admitted - queued) // 1_000_000,
                             "finality_ms": (finalized - admitted) // 1_000_000,
                             "rpc_ms": (time.monotonic_ns() - sent) // 1_000_000}
                    sys.stderr.write(json.dumps(event, separators=(",", ":")) + "\n")
                except (OSError, ValueError, AttributeError):
                    pass
        return dict(job, lease_token=token) if job else job

    def prices(self, model, *, roster=None):
        pair = correction_pair(self.routes)
        if not pair:
            # `roster` is a frozen roster ID (or named P-panel/email stage) for
            # an explicitly approved safety-retention lane. The price reader
            # still binds it to that roster's route and model before admission.
            if roster is not None and not isinstance(roster, str):
                raise ValueError("safety-retention roster must be a frozen name")
            return self._route_prices(model, roster=roster)
        if roster is not None:
            raise ValueError("a correction pair has no safety-retention roster")
        # Don't buy half of a comparison. Keep a failed check scoped to its route.
        if model not in pair:
            raise ValueError("unexpected correction assignment")
        prices = {m: self._route_prices(m, training=True) for m in pair}
        self._require_training_vault(pair[0])
        return prices[model]

    @staticmethod
    def _require_training_vault(teacher):
        from lab_arena import collection_vault
        from lab_arena.lead_orders.vault_client import VaultUnavailable
        from lead_order_vault import trust

        try:
            collection_vault.client().require_training_chat()
        except (VaultUnavailable, trust.TrustError, ValueError) as exc:
            # A stale boot must not quarantine the shared control on other jobs.
            raise HeldRoute(teacher, CatalogError(
                "training_vault_unavailable", "attested training capability unavailable",
            ), whole_pack=True) from exc

    def claim_pool(self, experiment, harness_commit, *, expected_model="*"):
        from lab_arena.collection_programs import paired_followup

        pair = paired_followup(experiment.raw)
        if expected_model is not None and pair:
            # A dedicated Mini source is useful only when both corrections can run.
            self._require_training_vault(pair[0])
            from lab_arena.collection_prices import check_teacher_catalog
            from lab_arena.collection_intake import STANDING_ROUTES
            for model in pair:
                pin = STANDING_ROUTES[model]
                try:
                    check_teacher_catalog(model, pin.tag, pin.revision)
                except CatalogError as exc:
                    raise HeldRoute(model, exc, whole_pack=True) from exc
        return super().claim_pool(experiment, harness_commit, expected_model=expected_model)

    def _route_prices(self, model, *, training=False, roster=None):
        try:
            if training:
                return endpoint_prices(self.routes, models=[model], correction=True)
            if roster is not None:
                return endpoint_prices(self.routes, models=[model], roster=roster)
            return endpoint_prices(self.routes, models=[model])
        except CatalogError as exc:
            # With no preflight, there is no provider POST or ambiguous lease.
            self._rpc(
                "route_backoff",
                model=model,
                route=self.routes[model],
                wait=retry_after_seconds(exc.retry_after),
            )
            raise HeldRoute(model, exc, whole_pack=training) from exc

    def respect_retry_after(self, model, header):
        seconds = retry_after_seconds(header)
        if seconds > 0:
            self._rpc(
                "route_backoff",
                model=model,
                route=self.routes[model],
                wait=seconds,
            )
