"""Independent reviewer only. Authorize a single current residual, never a wallet vote.

Run on the reviewer's host with the separately provisioned database identity,
a dedicated non-exportable KMS signer and the reviewed release. Neither the
gateway nor a miner gets access to these credentials. No model or payment API.
"""

from __future__ import annotations

import argparse
import base64
from contextlib import closing, contextmanager
from fractions import Fraction
import json
import os
from pathlib import Path
import time
from urllib.request import urlopen

from Leadpoet.utils.subnet_epoch import OFFICIAL_BITTENSOR_ARCHIVE_ENDPOINT
from lab_arena import chain, collection_distributions as distribution, collection_rewards, signing
from lab_arena.local_weight_signer import HostValidatorChainSource, HttpsJsonRpcTransport
from lab_arena.validator import FINNEY_SN71_API_BASE_URL, FINNEY_SN71_SIGNING_KEY_HASH
from lab_arena.wiring import ChainReadsAdapter
from leadpoet_canonical import arena_weights as weights, muse_rewards as muse
from leadpoet_canonical.lab_arena_rewards import sha256_json

LOGIN = "arena_muse_reviewer"
LIVE = "wss://entrypoint-finney.opentensor.ai:443"


def require(test, message):
    if not test:
        raise ValueError(message)


def history(frame, gateway_der):
    """Authenticate the two ordinary or V2 states, including their exact epoch bindings."""
    require(signing.public_key_hash(gateway_der) == FINNEY_SN71_SIGNING_KEY_HASH, "gateway identity")
    epoch, start = frame["epoch"], frame["prior"]["valid_until_block"] + 1
    for n, doc in enumerate((frame["prior"], frame["matured"]), 1):
        weights.verify_accepted_weight_state_signature(
            doc, public_key_der=gateway_der, expected_public_key_hash=FINNEY_SN71_SIGNING_KEY_HASH
        )
        require(
            (
                doc["network"],
                doc["netuid"],
                doc["genesis_hash"],
                doc["epoch"],
                doc["burn_hotkey"],
                doc["valid_from_block"],
                doc["valid_until_block"],
            )
            == (
                "finney",
                71,
                muse._FINNEY,
                epoch - n,
                muse.MANAGED_HOTKEYS[0],
                start - 360 * n,
                start - 1 - 360 * (n - 1),
            ),
            "wrong prior payment state",
        )


def distribution_at(graph, rpc, prior):
    """Read B directly. Never require Q to exist before proving its preceding event."""
    b = prior["valid_until_block"] + 1
    parent, block = [graph.finalized_block_hash(n) for n in (b - 1, b)]
    previous = distribution.registry_at(rpc, b - 1, parent)
    current = distribution.registry_at(rpc, b, block)
    events = distribution.miner_events(graph.client.get_events(block), {len(previous), len(current)})
    i, amounts = events[0]
    paid = {}
    for uid, amount in enumerate(amounts):
        if amount:
            require(
                uid < min(len(previous), len(current)) and previous[uid] == current[uid],
                "ambiguous recipient",
            )
            paid[current[uid]] = amount
    return muse.public_receipt(
        dict(
            epoch=prior["epoch"],
            boundary=b,
            event_index=i,
            block_hash=block,
            parent_hash=parent,
            state_hash=prior["state_hash"],
            burn_hotkey=prior["burn_hotkey"],
            total_miner_rao=sum(amounts),
            miner_emissions_rao=paid,
            ambiguous_recipient_uids=[],
            other_mechanism_miner_rao={str(k): sum(v) for k, (_, v) in events.items() if k},
        )
    )


def proposal(frame, event, key):
    """Use only the current pinned technical result and exact whole-microdollar ledger."""
    q, value = frame["epoch"], frame["valuation"]
    start, burn = value["block"], frame["prior"]["burn_hotkey"]
    weights._validate_emission_valuation(value, start)
    winner = frame["winner"]
    require(set(winner) == set(muse.RESULT_FIELDS), "unexpected winner")
    require(
        key.public_key_der == muse.REVIEWER_PUBLIC_KEY_DER
        and key.public_key_hash == frame["reviewer"] != FINNEY_SN71_SIGNING_KEY_HASH,
        "reviewer identity",
    )
    basis = dict(frame["quotes"])
    require(
        "valuation" not in basis and basis["schema_version"] == weights.COLLECTION_BASIS_SCHEMA,
        "invalid source quotes",
    )
    basis["valuation"] = value if basis["job_count"] else None
    weights.validate_collection_basis(basis, q, start)
    supply = frame["suppliers"]
    require(type(supply) is dict, "missing supplier ledger")
    market = None
    if supply:
        market = dict(
            schema_version=weights.TOOL_MARKET_SCHEMA,
            epoch=q,
            emission_microusd=value["emission_microusd"],
            allocations_microusd=supply,
        )
        if not basis["job_count"]:
            market["valuation"] = value
        weights.validate_tool_market(market, basis, epoch=q, start_block=start, burn=burn)
    reserve = frame["reserve"]
    require(type(reserve) is int and reserve > 0, "unknown reserve")
    target = (
        value["emission_microusd"] - reserve - sum(basis["quotes_microusd"].values()) - sum(supply.values())
    )
    require(
        winner["hotkey"] not in set(supply) | set(basis["quotes_microusd"])
        and target * 65535 >= value["emission_microusd"],
        "no independent residual",
    )
    before = frame["prior"]["state_hash"]
    settled = muse.settlement_hash(event)
    award = dict(
        **winner,
        schema_version=muse.AWARD_SCHEMA,
        epoch=q,
        genesis_hash=muse._FINNEY,
        valid_from_block=start,
        valid_until_block=start + 359,
        prior_state_hash=before,
        reviewer_key_hash=key.public_key_hash,
        reserve_microusd=reserve,
        amount_microusd=target,
        basis_sha256=muse.basis_hash(basis, burn, market),
        settlement_sha256=settled,
        transition_sha256=muse.transition_hash(before, q - 1, muse.MANAGED_HOTKEYS, settled),
    )
    reviewed = muse.tenure(award)
    require(
        (reviewed["first_epoch"], reviewed["end_epoch"], reviewed["release_sha256"])
        == (frame["first"], frame["end"], frame["release"]),
        "wrong release or replaced winner",
    )
    if not supply and not basis["job_count"]:
        award["valuation"] = value
    draft = dict(
        schema_version=weights.WEIGHT_STATE_V2,
        epoch=q,
        network="finney",
        netuid=71,
        genesis_hash=muse._FINNEY,
        valid_from_block=start,
        valid_until_block=start + 359,
        burn_hotkey=burn,
        reward_basis=basis,
        muse_award=award,
    )
    if market:
        draft["tool_market"] = market
    return draft


def protect(state, hotkeys):
    """Pre-sign cross-check of the exact normalized grid, also checked by every voter."""
    burn = state["burn_hotkey"]
    grant = state["muse_award"]
    budget = muse.award_valuation(grant, state)["emission_microusd"]
    amounts = dict(state["reward_basis"]["quotes_microusd"])
    for hk, n in state.get("tool_market", {}).get("allocations_microusd", {}).items():
        amounts[hk] = amounts.get(hk, 0) + n
    require(
        len(hotkeys) == len(set(hotkeys))
        and set(amounts) <= set(hotkeys)
        and hotkeys[grant["uid"]] == grant["hotkey"]
        and burn in hotkeys
        and burn not in amounts,
        "missing payment identity",
    )
    ordinary = {h: Fraction(n, budget) for h, n in amounts.items()}
    ordinary[burn] = 1 - sum(ordinary.values())
    split = dict(ordinary)
    split[burn] = Fraction(grant["reserve_microusd"], budget)
    split[grant["hotkey"]] = Fraction(grant["amount_microusd"], budget)
    old = dict(weights._quantize(hotkeys, ordinary))
    new = dict(weights._quantize(hotkeys, split))
    require(
        sum(split.values()) == 1
        and len(new) == len(split)
        and all(
            new[i] * sum(old.values()) >= old.get(i, 0) * sum(new.values())
            for i, k in enumerate(hotkeys)
            if k in amounts
        ),
        "adverse rounding",
    )


def review_once(db, q, evidence, gateway_der, key):
    frame = db.frame(q)
    require(frame["epoch"] == q, "wrong frame")
    if frame["status"] in ("consumed", "accepted"):
        # A used or uncertain authorization cannot be replaced. An authorized
        # grant is not an accepted state, let alone a finalized payment.
        return frame["status"]
    require(frame["status"] in ("proving", "open"), "no active review")
    history(frame, gateway_der)
    start = frame["prior"]["valid_until_block"] + 1
    evidence.window(q, start)
    receipt = muse.public_receipt(evidence.receipt(frame["prior"]))
    # All slow archive work precedes the price request. Read B and the actual
    # previous reveals, never a proposed Q or a previously issued approval.
    evidence.prove(start, frame, receipt)
    db.pricing(q)
    while True:
        evidence.window(q, start)
        current = db.frame(q)
        if current["status"] != "proving":
            break
        time.sleep(2)
    require(
        current["status"] == "open"
        and current["epoch"] == q
        and current["prior"] == frame["prior"]
        and current["matured"] == frame["matured"]
        and current["winner"] == frame["winner"]
        and current["release"] == frame["release"]
        and current["frame_sha256"]
        == sha256_json({k: v for k, v in current.items() if k != "frame_sha256"}).split(":")[1],
        "changed review frame",
    )
    frame = current
    require(
        start == frame["valuation"]["block"]
        and receipt["block_hash"] == frame["valuation"]["block_hash"]
        and receipt["total_miner_rao"] == frame["valuation"]["miner_alpha_rao"],
        "wrong emission",
    )
    state = proposal(frame, receipt, key)
    observed = evidence.valuation(start)
    require(
        {k: v for k, v in observed.items() if k != "observed_at"}
        == {k: v for k, v in frame["valuation"].items() if k != "observed_at"}
        and 0 <= observed["observed_at"] - frame["valuation"]["observed_at"] <= 900,
        "price changed",
    )
    protect(state, evidence.owner(state))
    require(db.frame(q) == frame, "obligations or authority changed")
    until = evidence.window(q, start)
    award = state["muse_award"]
    award["signature_b64"] = base64.b64encode(key.sign(muse.award_message(award))).decode("ascii")
    muse.validate_award(award, dict(state, signature={"public_key_hash": FINNEY_SN71_SIGNING_KEY_HASH}))
    until = min(until, evidence.window(q, start))
    require(
        db.authorize(award, receipt, frame["frame_sha256"], until) == award, "unconfirmed database response"
    )
    return "authorized"


class ChainEvidence:
    def __init__(self, graph, source, rpc):
        self.graph, self.source, self.rpc = graph, source, rpc
        self.reads = ChainReadsAdapter(graph)

    def receipt(self, prior):
        return distribution_at(self.graph, self.rpc, prior)

    def window(self, q, start):
        scope = self.reads.accepted_weight_epoch_scope()
        require(
            scope["epoch"] == q
            and scope["valid_from_block"] == start
            and scope["valid_until_block"] == start + 359
            and scope["genesis_hash"].removeprefix("0x") == muse._FINNEY,
            "not current",
        )
        blocks, age = self.reads.muse_boundary_age(start)
        require(muse.review_open(blocks, age), "review expired")
        return int(time.time()) - age + muse.REVIEW_SECONDS

    def valuation(self, start):
        return collection_rewards.emission_valuation(self.graph, start)

    def prove(self, start, frame, receipt):
        # A fresh boundary still pays Q-2. Wait for the Q-1 reveals, then require
        # the actual three transitions. Elapsed blocks alone are never proof.
        while self.graph.finalized_head().number < start + 12:
            self.window(frame["epoch"], start)
            time.sleep(6)
        snap = self.source.read_finalized_snapshot(netuid=71, epoch_id=frame["epoch"])
        scope = dict(
            valid_from_block=start,
            valid_until_block=start + 359,
            burn_hotkey=frame["prior"]["burn_hotkey"],
            genesis_hash=muse._FINNEY,
        )
        before, h, live, head = self.source.verify_muse_history(
            scope, snap, frame["matured"], frame["prior"], receipt
        )
        self.source._muse_recipient(frame["winner"], scope["burn_hotkey"], before, h)
        self.source._muse_recipient(frame["winner"], scope["burn_hotkey"], live, head)

    def owner(self, state):
        live = self.graph.metagraph(finalized=True, refresh=True)
        require(
            live.netuid == 71
            and state["valid_from_block"] <= live.block_number <= state["valid_until_block"]
            and live.block_hash == self.graph.finalized_block_hash(live.block_number),
            "wrong owner snapshot",
        )
        muse.validate_muse_recipient(
            state["muse_award"], live.hotkeys, live.coldkeys, live.validator_permit, state["burn_hotkey"]
        )
        return live.hotkeys


class Database:
    def __init__(self, ca):
        import psycopg2
        from scripts.arena_rds_migration import HOST

        require(not any(k.startswith("PG") for k in os.environ), "ambient libpq configuration")
        self.conn = psycopg2.connect(
            host=HOST,
            user=LOGIN,
            port=5432,
            dbname="postgres",
            sslmode="verify-full",
            sslrootcert=str(ca.resolve(strict=True)),
            gssencmode="disable",
            options="-c statement_timeout=6000 -c idle_session_timeout=300000",
            connect_timeout=6,
        )
        self.conn.autocommit = True
        self.armed = set()
        self.pricing_epoch = None

    def close(self):
        self.conn.close()

    def _query(self, sql, args):
        with self.conn.cursor() as cur:
            require(self.conn.info.ssl_in_use, "direct TLS required")
            cur.execute("SELECT session_user,current_user")
            require(cur.fetchone() == (LOGIN, LOGIN), "wrong review login")
            cur.execute(sql, args)
            return cur.fetchone()[0]

    def arm(self, q):
        if q not in self.armed:
            require(self._query("select pg_try_advisory_lock(71591359,%s)", (q,)), "another reviewer")
            self.armed.add(q)
        else:
            # Do not recursively acquire the lock or idle out before the boundary.
            require(
                self._query(
                    """select exists(select from pg_locks where pid=pg_backend_pid()
                    and locktype='advisory' and classid=71591359 and objid::bigint=%s
                    and objsubid=2 and mode='ExclusiveLock' and granted)""",
                    (q,),
                ),
                "lost reviewer lease",
            )

    def pricing(self, q):
        require(
            getattr(self, "pricing_epoch", None) is None
            and q in self.armed
            and self._query("select pg_try_advisory_lock(71591360,%s)", (q,)),
            "pricing already active",
        )
        self.pricing_epoch = q

    def release(self, q):
        if getattr(self, "pricing_epoch", None) == q:
            self._query("select pg_advisory_unlock(71591360,%s)", (q,))
            self.pricing_epoch = None
        self._query("select pg_advisory_unlock(71591359,%s)", (q,))
        self.armed.discard(q)

    def frame(self, q):
        return self._query("select public.muse_review_frame_v1(%s)", (q,))

    def authorize(self, award, receipt, digest, expires):
        from psycopg2.extras import Json

        return self._query(
            "select public.muse_review_authorize_v1(%s,%s,%s,%s)",
            (Json(award), Json(receipt), digest, expires),
        )


@contextmanager
def review_record(root, rule, q):
    """Retain an incomplete review across crashes and supervisor restarts."""
    if root is None:
        yield
        return
    path = root / "unresolved.json"
    with path.open("x") as f:
        json.dump(dict(release=rule["release_sha256"], epoch=q), f)
        f.flush()
        os.fsync(f.fileno())
    directory = os.open(root, os.O_DIRECTORY)
    try:
        os.fsync(directory)
        yield
        # Link before unlink. Never overwrite a prior record or clear an
        # uncertain result. A second process cannot reuse the same epoch.
        os.link(path, root / f"review-{q}.json")
        path.unlink()
        os.fsync(directory)
    finally:
        os.close(directory)


def supervise(db, evidence, rule, gateway_der, key, *, serve=False, journal=None):
    """One process per finite reviewed term. No scheduler, claims or catch-up."""
    require(
        key.public_key_der == muse.REVIEWER_PUBLIC_KEY_DER
        and key.public_key_hash != FINNEY_SN71_SIGNING_KEY_HASH,
        "ineligible reviewer",
    )
    require(signing.public_key_hash(gateway_der) == FINNEY_SN71_SIGNING_KEY_HASH, "wrong gateway")
    first, end = rule["first_epoch"], rule["end_epoch"]
    require(2 <= first < end <= first + muse.TERM_EPOCHS, "invalid term")
    if journal is not None:
        require(not (journal / "unresolved.json").exists(), "independent recovery required")
    last = first - 1
    while True:
        scope = evidence.reads.accepted_weight_epoch_scope()
        q = scope["epoch"]
        if q >= end:
            return "expired"
        if q + 1 < first:
            return "before_term"
        if serve and first <= q + 1 < end:
            db.arm(q + 1)
        if q >= first and q > last:
            db.arm(q)
            last = q
            try:
                if journal is not None and (journal / f"review-{q}.json").exists():
                    result = "already_reviewed"
                else:
                    with review_record(journal, rule, q):
                        result = review_once(db, q, evidence, gateway_der, key)
            except Exception:
                # No handoff into another epoch on unreconciled history.
                if serve and q + 1 < end:
                    db.release(q + 1)
                raise
            finally:
                db.release(q)
            print(json.dumps({"epoch": q, "status": result}), flush=True)
            if not serve or q + 1 >= end:
                return result
        elif not serve:
            return "outside_term"
        time.sleep(12)


def run(ca, key_arn, round_id=None, *, serve=False):
    require(muse.REVIEWED_RESULTS and muse.REVIEWER_PUBLIC_KEY_DER, "no independent release")
    (rule,) = [r for r in muse.REVIEWED_RESULTS if r["result"]["round_id"] == round_id]
    require(key_arn.startswith("arn:aws:kms:") and ":key/" in key_arn, "dedicated KMS key required")
    import pwd

    journal = Path(pwd.getpwuid(os.geteuid()).pw_dir) / ".sn71-review"
    journal.mkdir(mode=0o700, exist_ok=True)
    require(
        journal.resolve() == journal
        and journal.stat().st_uid == os.geteuid()
        and not journal.stat().st_mode & 0o077,
        "unsafe reviewer journal",
    )
    cfg = chain.ArenaChainConfig(LIVE, 71, "finney", 8)
    cutover = chain.load_arena_cutover({})
    with urlopen(FINNEY_SN71_API_BASE_URL + "/arena/v1/signing-key", timeout=8) as src:
        der = signing.load_public_key_from_document(json.loads(src.read(16384)))
    with closing(chain.ArenaChain(cfg, chain.connect_substrate(cfg))) as graph, closing(Database(ca)) as db:
        with closing(HttpsJsonRpcTransport(LIVE, timeout_seconds=8)) as live, closing(
            HttpsJsonRpcTransport(OFFICIAL_BITTENSOR_ARCHIVE_ENDPOINT, timeout_seconds=8)
        ) as archive:
            source = HostValidatorChainSource(
                live_transport=live,
                archive_transport=archive,
                cutover_manifest=cutover.to_dict(),
                finalization_sleep=time.sleep,
            )
            return supervise(
                db,
                ChainEvidence(graph, source, archive),
                rule,
                der,
                signing.KmsSigner(key_arn, region_name=key_arn.split(":")[3]),
                serve=serve,
                journal=journal,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ca", required=True, type=Path)
    parser.add_argument("--round-id", required=True)
    parser.add_argument("--reviewer-key-arn", required=True)
    parser.add_argument("--serve", action="store_true")
    args = parser.parse_args()
    try:
        print(run(args.ca, args.reviewer_key_arn, args.round_id, serve=args.serve))
    except Exception as error:
        raise SystemExit("Muse authorization withheld: " + type(error).__name__) from None
