"""Project public contributions and verified native payments from the existing ledgers."""

from dataclasses import dataclass
from datetime import datetime
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
import re

from lab_arena.store import ArenaStoreUnavailable
from scripts.collection_review import read_file

PAGE_SIZE = 25
# The writer and reader must recognize the same bounded set of signed predecessor epochs.
MAX_INSPECTED_WEIGHT_LAG = 3
READ_ERRORS = (OSError, ValueError, TypeError, KeyError)


@dataclass(frozen=True)
class _Payment:
    amounts: dict
    pool_rao: int | None
    closed_at: str | None
    digest: str
    quote_state: str | None
    block: int | None
    block_hash: str | None
    event_index: int | None
    marked_microusd: dict
    under_review: bool
    quotes: dict
    attributable_gross: dict


# A refreshed roster and private statements may scan the same long history.
# Cache only parsed, immutable receipts. A missing receipt is always retried.
@lru_cache(maxsize=1024)
def _payment_receipt(path: Path, epoch: int) -> _Payment:
    # The settlement watcher publishes each epoch file exactly once by atomic link.
    data = read_file(path, maximum=4 << 20)
    receipt = json.loads(data)
    if (receipt["schema"] != "leadpoet.collection.revealed_payment.v1"
            or receipt["result"] not in ("collection_recipients_observed", "inspect")
            or receipt["quote_epoch"] != epoch or receipt["distribution_epoch"] != epoch + 1):
        raise ValueError("unconfirmed collection settlement")
    under_review = receipt["result"] == "inspect"
    if under_review and not isinstance(receipt.get("ambiguous_recipient_uids"), list):
        raise ValueError("missing native recipient evidence")
    result = {}
    marks = {}
    for hotkey, quote in receipt["quotes_microusd"].items():
        amount = receipt["amounts"][hotkey]
        paid = amount["actual_rao"]
        if hotkey in receipt.get("supplier_targets_microusd", {}):
            if paid is not None:
                raise ValueError("unseparated collection and marketplace earnings")
            continue  # Combined UID earnings cannot be reported as lab income.
        if (hotkey == receipt["burn_hotkey"] or type(quote) is not int or quote <= 0
                or amount["quoted_microusd"] != quote or type(paid) is not int or paid < 0
                or receipt["miner_emissions_rao"].get(hotkey, 0) != paid):
            raise ValueError("settlement amount mismatch")
        result[hotkey] = (quote, paid)
        mark = amount.get("actual_microusd_at_signed_price")
        if type(mark) is int and mark >= 0:
            marks[hotkey] = mark
    pool = receipt.get("total_miner_rao")
    emissions = receipt["miner_emissions_rao"]
    if (type(pool) is not int or pool <= 0
            or any(type(value) is not int or value < 0 for value in emissions.values())
            or sum(emissions.values()) != pool):
        pool = None
    if under_review and pool is None and not receipt["ambiguous_recipient_uids"]:
        raise ValueError("invalid native emission total")
    gross = {}
    if (under_review and pool is not None and not receipt["ambiguous_recipient_uids"]
            and isinstance(receipt.get("other_mechanism_miner_rao"), dict)
            and all(type(v) is int and v == 0 for v in receipt["other_mechanism_miner_rao"].values())):
        gross = {hotkey: paid for hotkey, (_, paid) in result.items()}
    return _Payment(result, pool, receipt.get("closed_at"), sha256(data).hexdigest(),
                    receipt.get("state_hash"), receipt.get("boundary"), receipt.get("block_hash"),
                    receipt.get("event_index"), marks, under_review, receipt["quotes_microusd"], gross)


@lru_cache(maxsize=128)
def _resolution(path: Path, epoch: int) -> tuple[str, tuple[int, ...]]:
    # The settlement watcher links this file once, after it names the signed states
    # whose finalized validator vectors produced an inspected payment.
    resolution = json.loads(read_file(path, maximum=1 << 20))
    applied = resolution["applied_weight_states"]
    if (resolution["schema"] != "leadpoet.collection.settlement_resolution.v1"
            or resolution["result"] != "signed_collection_weights_observed"
            or resolution["quote_epoch"] != epoch or resolution["distribution_epoch"] != epoch + 1
            or not isinstance(applied, dict) or not applied
            or not all(key.isdigit() and epoch - MAX_INSPECTED_WEIGHT_LAG <= int(key) <= epoch for key in applied)):
        raise ValueError("invalid settlement resolution")
    return resolution["settlement_sha256"], tuple(sorted(map(int, applied)))


def _applied_epochs(directory, epoch, receipt):
    """Only a resolution for these exact receipt bytes can attribute inspected earnings."""
    if not receipt.attributable_gross:
        return ()
    try:
        digest, applied = _resolution(directory / "settlement-resolutions" / f"{epoch}.json", epoch)
    except READ_ERRORS:
        return ()
    return applied if digest == receipt.digest else ()


def _settlement_progress(directory):
    try:
        status = json.loads(read_file(directory / "status.json", maximum=4 << 20))
        # A failed watcher read omits the current section and retains its verified cursor.
        progress = status["settlement"] if "settlement" in status else status["last_read"]["settlement"]
        return progress if isinstance(progress, dict) else {}
    except READ_ERRORS:
        return {}


def _pending_gross(directory, epoch, target, hotkey):
    """Show a verified native emission while the separate validator attribution proof catches up."""
    try:
        root = directory / "distributions"
        quote, paid = (json.loads(read_file(root / f"{n}.json", maximum=4 << 20)) for n in (epoch, epoch + 1))
        if not isinstance(quote, dict) or not isinstance(paid, dict):
            return {}
        amounts, others = paid["miner_emissions_rao"], paid["other_mechanism_miner_rao"]
        if (quote["epoch"] != epoch or paid["epoch"] != epoch + 1 or quote["state_hash"] != target["state_hash"]
                or quote["quotes_microusd"][hotkey] != target["quote_microusd"]
                or type(paid["boundary"]) is not int or not 0 < quote["boundary"] < paid["boundary"]
                or not re.fullmatch(r"0x[0-9a-f]{64}", paid["block_hash"])
                or type(paid["event_index"]) is not int or paid["event_index"] < 0
                or datetime.fromisoformat(paid["closed_at"]).utcoffset() is None
                or paid["ambiguous_recipient_uids"] != [] or not isinstance(others, dict) or any(others.values())
                or not isinstance(amounts, dict) or any(type(v) is not int or v < 0 for v in amounts.values())
                or type(paid["total_miner_rao"]) is not int or sum(amounts.values()) != paid["total_miner_rao"]
                or amounts.get(hotkey, 0) <= 0):
            return {}
        return {"observed_gross_alpha_rao": str(amounts[hotkey]), "distribution_epoch": epoch + 1,
                "block": paid["boundary"], "block_hash": paid["block_hash"], "event_index": paid["event_index"],
                "closed_at": paid["closed_at"]}
    except READ_ERRORS:
        return {}


def statement_payments(targets, hotkey, directory):
    """Attach only this hotkey's verified chain receipt to its corresponding target."""
    if not targets:
        return []
    through = _settlement_progress(directory).get("through")

    def payment(target):
        epoch = target["epoch"]
        if type(epoch) is not int or epoch < 0:
            return {"status": "unavailable"}
        if target["state_hash"] is None:
            return {"status": "awaiting_signature"}
        # The watcher links an immutable receipt before it advances status.json.
        try:
            receipt = _payment_receipt(directory / "settlements" / f"{epoch}.json", epoch)
            if (receipt.quote_state != target["state_hash"] or receipt.quotes[hotkey] != target["quote_microusd"]
                    or not isinstance(receipt.block_hash, str) or not re.fullmatch(r"0x[0-9a-f]{64}", receipt.block_hash)
                    or type(receipt.block) is not int or receipt.block < 1
                    or type(receipt.event_index) is not int or receipt.event_index < 0
                    or datetime.fromisoformat(receipt.closed_at).utcoffset() is None):
                raise ValueError("receipt differs from the signed target or finalized block")
            event = {"distribution_epoch": epoch + 1, "block": receipt.block, "block_hash": receipt.block_hash,
                     "event_index": receipt.event_index, "closed_at": receipt.closed_at}
            if receipt.under_review:
                applied = _applied_epochs(directory, epoch, receipt)
                if applied and hotkey in receipt.attributable_gross:
                    return {"status": "confirmed", "paid_alpha_rao": str(receipt.attributable_gross[hotkey]),
                            "marked_microusd_at_signed_price": receipt.marked_microusd.get(hotkey),
                            "applied_weight_epochs": list(applied), **event}
                if hotkey in receipt.attributable_gross:
                    event["observed_gross_alpha_rao"] = str(receipt.attributable_gross[hotkey])
                return {"status": "under_review", **event}
            if receipt.pool_rao is None:
                raise ValueError("invalid finalized distribution total")
            _, paid = receipt.amounts[hotkey]
            return {"status": "confirmed", "paid_alpha_rao": str(paid),
                    "marked_microusd_at_signed_price": receipt.marked_microusd.get(hotkey), **event}
        except FileNotFoundError:
            if type(through) is int and epoch > through:
                return {"status": "pending_receipt", **_pending_gross(directory, epoch, target, hotkey)}
            return {"status": "unavailable"}
        except READ_ERRORS:
            return {"status": "unavailable"}

    return [{**target, "payment": payment(target)} for target in targets]


def _latest_payout(progress, settlement):
    """Compare all recipients of the same payment, including burn in the denominator only."""
    try:
        through = progress["through"]
        if type(through) is not int:
            raise ValueError("invalid settlement cursor")
        if "last_paid" not in progress:
            return {"status": "none"}
        last = progress["last_paid"]
        epoch = last["quote_epoch"]
        if (type(epoch) is not int or not 0 <= epoch <= through
                or last["distribution_epoch"] != epoch + 1
                or last["result"] not in ("collection_recipients_observed", "inspect")):
            raise ValueError("unconfirmed payout")
        payment, resolved = settlement(epoch)
        if (payment is None or payment.digest != last["receipt_sha256"] or payment.pool_rao is None
                or payment.under_review != (last["result"] == "inspect")
                or datetime.fromisoformat(payment.closed_at).utcoffset() is None):
            raise ValueError("invalid payout receipt")
        if payment.under_review:
            if not resolved or payment.attributable_gross.keys() != payment.quotes.keys():
                raise ValueError("unresolved payout receipt")
        return {
            "status": "confirmed", "epoch": epoch + 1, "closed_at": payment.closed_at,
            "shares": {key: paid * 100 / payment.pool_rao for key, (_, paid) in payment.amounts.items()},
        }
    except READ_ERRORS:
        return {"status": "unavailable"}


@dataclass(frozen=True)
class _VerifiedTotal:
    """A sum for this roster only. persist_receipt refuses to replace a
    published settlement or resolution, so only uncounted quotes can change.
    """
    directory: Path
    through: int
    paid: int
    pending: tuple[tuple[int, int], ...]

    def summary(self):
        return {"paid_alpha_rao": str(self.paid), "payout_status": "pending" if self.pending else "confirmed"}


@dataclass
class _Miner:
    details: dict
    quotes: tuple[tuple[int, int], ...]
    verified: _VerifiedTotal | None = None

    def payout(self, directory, through, settlement):
        if not self.quotes:
            return {"paid_alpha_rao": "0", "payout_status": "confirmed"}
        unavailable = {"paid_alpha_rao": None, "payout_status": "unavailable"}
        if type(through) is not int:
            return unavailable

        # Each roster refresh creates new miners. Within this roster, only
        # newly settled quotes need checking unless the watcher rolls back.
        prior = self.verified
        if prior is not None and prior.directory == directory and through >= prior.through:
            if through == prior.through or not prior.pending:
                return prior.summary()
            paid, quotes = prior.paid, prior.pending
        else:
            paid, quotes = 0, self.quotes

        hotkey = self.details["hotkey"]
        pending = []
        for item in quotes:
            epoch, quote = item
            if epoch > through:
                pending.append(item)
                continue
            receipt, resolved = settlement(epoch)
            if receipt is None:
                return unavailable
            if receipt.under_review:
                if receipt.quotes.get(hotkey) != quote:
                    return unavailable
                if not resolved or hotkey not in receipt.attributable_gross:
                    return {**unavailable, "payout_reason": "settlement_under_review"}
                paid += receipt.attributable_gross[hotkey]
            else:
                # Combined supplier earnings have a quote but no separable lab amount.
                observed = receipt.amounts.get(hotkey)
                if observed is None or observed[0] != quote:
                    return unavailable
                paid += observed[1]

        # Publish one complete value. A concurrent reader may have a different
        # cursor, so return this request's result even if another one finishes.
        total = _VerifiedTotal(directory, through, paid, tuple(pending))
        self.verified = total
        return total.summary()


def _public_miner(row):
    """Keep only public scalars and a private copy of the quotes used to reconcile them."""
    hotkey, joined, funded, runs = (row[k] for k in ("hotkey", "joined_at", "last_funded_at", "funded_runs"))
    epochs = row["epochs"]
    if (not isinstance(hotkey, str) or type(runs) is not int
            or any(value is not None and not isinstance(value, str) for value in (joined, funded))
            or not isinstance(epochs, dict) or any(type(quote) is not int for quote in epochs.values())):
        raise ValueError("invalid contributor fields")
    quotes = tuple((int(key), quote) for key, quote in epochs.items())
    details = {"hotkey": hotkey, "joined_at": joined, "last_funded_at": funded, "funded_runs": runs,
               "earned_quote_microusd": str(sum(epochs.values()))}
    return _Miner(details, quotes)


class MinerRoster:
    """Public fields and verified totals for one cursor, discarded on store refresh."""

    def __init__(self, rows):
        if not isinstance(rows, list) or len(rows) > PAGE_SIZE + 1:
            raise ArenaStoreUnavailable("unavailable collection contributors")
        try:
            self._miners = tuple(_public_miner(row) for row in rows[:PAGE_SIZE])
        except (KeyError, ValueError, TypeError) as exc:
            raise ArenaStoreUnavailable("invalid collection contributor") from exc
        self._has_more = len(rows) > PAGE_SIZE

    def __len__(self):
        """Miners on this page, so a refresh can report what it read."""
        return len(self._miners)

    def page(self, directory: Path):
        progress = _settlement_progress(directory)
        through = progress.get("through")
        settled = {}

        def settlement(epoch):
            # One observation per epoch for the roster and the chart, even if a file
            # is missing. A proof linked after this read is visible on the next page.
            cached = settled.get(epoch)
            if cached is not None:
                return cached
            try:
                receipt = _payment_receipt(directory / "settlements" / f"{epoch}.json", epoch)
            except READ_ERRORS:
                result = (None, False)
            else:
                resolved = receipt.under_review and bool(_applied_epochs(directory, epoch, receipt))
                result = (receipt, resolved)
            settled[epoch] = result
            return result

        miners = [{**miner.details, **miner.payout(directory, through, settlement)} for miner in self._miners]
        return {"miners": miners, "next": miners[-1]["hotkey"] if self._has_more else None,
                "latest_payout": _latest_payout(progress, settlement)}


def public_page(rows, directory: Path):
    return MinerRoster(rows).page(directory)
