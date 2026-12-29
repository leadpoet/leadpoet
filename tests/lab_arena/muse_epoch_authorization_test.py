"""Exercise the actual publish RPC and native trigger on disposable PostgreSQL."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from datetime import datetime, timezone
import time

from psycopg2.extras import Json
import pytest

from lab_arena import signing, weight_state
from leadpoet_canonical import muse_rewards as muse
from tests.lab_arena.collection_funding_concentration_pg_test import (  # noqa: F401
    current, db, funding, install, pool, ranked_pool,
)
from tests.lab_arena.collection_rewards_test import BURN, GENESIS, SIGNER
from tests.test_muse_rewards import OWNER, WINNER, award


EPOCH = 205
ROUND = "registered-1"
PIN = "d"*64
ISSUE = "select public.lab_arena_publish_weight_state_v1('finney',71,205,%s,%s)"
READ = "select public.muse_epoch_evidence_v1(205)"


@pytest.fixture
def controller(funding):
    p = funding
    for n in (770, 771):
        with p.driver.connect(**p.dsn) as cn, cn.cursor() as cur:
            cur.execute(next((Path(__file__).resolve().parents[2] / "scripts").glob(f"{n}-*.sql")).read_text())
    history = "select jsonb_agg(to_jsonb(w) order by epoch) from lab_arena_accepted_weight_states w"
    before = p.sql(history)
    for n in (932, 1273, 1274, 1275):
        install(p, n)
    assert p.sql(history) == before
    assert p.sql(READ) == {}
    return p


def prepare(p, monkeypatch, *, reserve=20_000_000, end=345, floor=1, enrolled=True, tools=None):
    key = signing.LocalSigner.generate()
    monkeypatch.setattr(muse, "REVIEWER_PUBLIC_KEY_DER", key.public_key_der)
    t = int(time.time())
    p.sql("insert into muse_round_authority(round_id,release_sha256,opens,closes,frozen_at) "
          "values(%s,%s,%s,%s,now())", (ROUND, PIN, t-120, t-30), owner=True)
    if enrolled:
        terms = dict(round_id=ROUND, release_sha256=PIN, hotkey=WINNER, owner=OWNER, uid=3, commitment="e"*64)
        p.sql("insert into muse_signed_entries values(%s,%s,%s,3,%s,%s,%s)",
              (ROUND, WINNER, OWNER, terms["commitment"], Json(dict(terms=terms, consent="a"*128)),
               Json(dict(commitment=terms["commitment"], release_sha256=PIN, round_id=ROUND, hotkey=WINNER))),
              owner=True)
    prior = p.sql("select state_hash from lab_arena_accepted_weight_states where epoch=204 and netuid=71")
    val = p.sql("select valuation from collection_epoch_capacity where epoch=205", owner=True)
    basis = dict(p.rpc("reward_quotes", EPOCH), valuation=None)
    event = dict(epoch=204, state_hash=prior, boundary=val["block"], block_hash=val["block_hash"],
                 ambiguous_recipient_uids=[], miner_emissions_rao={BURN: 10}, total_miner_rao=10)
    digest = muse.settlement_hash(event)
    extra = {} if tools else {"valuation": val}
    if tools:
        tools["valuation"] = val
    paid = sum((tools or {}).get("allocations_microusd", {}).values())
    permit = award(key, market=tools, reserve=reserve, amount_microusd=val["emission_microusd"]-reserve-paid,
                   valid_from_block=val["block"], valid_until_block=val["block"]+359, epoch=EPOCH,
                   **extra, prior_state_hash=prior, settlement_sha256=digest,
                   basis_sha256=muse.basis_hash(basis, BURN, tools),
                   transition_sha256=muse.transition_hash(prior, EPOCH-1, muse.MANAGED_HOTKEYS, digest))
    winner = {k: permit[k] for k in muse.RESULT_FIELDS}
    p.sql("insert into muse_reigns(round_id,release_sha256,first_epoch,end_epoch,reserve_floor_microusd,"
          "reviewer_key_hash,winner) values(%s,%s,205,%s,%s,%s,%s)",
          (ROUND, PIN, end, floor, key.public_key_hash, Json(winner)), owner=True)
    monkeypatch.setattr(muse, "REVIEWED_RESULTS", (dict(first_epoch=EPOCH, end_epoch=end, release_sha256=PIN,
                                                       reserve_floor_microusd=1, result=winner),))
    args = dict(network="finney", netuid=71, genesis_hash=GENESIS, epoch=EPOCH,
                valid_from_block=val["block"], valid_until_block=val["block"]+359,
                issued_at=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                reward_basis=basis, burn_hotkey=BURN, tool_market=tools)
    return event, permit, args


def grant(p, event, permit, *, seconds=90, owner=True):
    p.sql("insert into muse_epoch_authorizations values(205,%s,%s,%s,clock_timestamp()+%s*interval '1 second')",
          (ROUND, Json(permit), Json(event), seconds), owner=owner)


def issue(p, doc):
    return p.sql(ISSUE, (doc["state_hash"], Json(doc)))["state"]


def test_one_grant_publishes_once_and_retirement_preserves_evidence(controller, monkeypatch):
    p = controller
    event, permit, args = prepare(p, monkeypatch)
    doc = weight_state.build_accepted_weight_state(SIGNER, **args, muse_award=permit)
    with pytest.raises(p.driver.Error):
        issue(p, doc)
    with pytest.raises(p.driver.Error):
        grant(p, event, permit, owner=False)
    with pytest.raises(p.driver.Error):
        grant(p, event, permit, seconds=-1)
    with pytest.raises(p.driver.Error):
        grant(p, dict(event, total_miner_rao=11), permit)
    grant(p, event, permit)
    result = dict(award=permit, settlement=event, first_epoch=205, release_sha256=PIN)
    assert p.sql(READ) == result
    with pytest.raises(p.driver.Error):
        p.sql("update muse_epoch_authorizations set expires_at=now()", owner=True)
    with pytest.raises(p.driver.Error):
        p.sql("update muse_reigns set first_epoch=204", owner=True)
    with pytest.raises(p.driver.Error):
        issue(p, dict(doc, muse_award=dict(permit, uid=7)))
    with pytest.raises(p.driver.Error):
        issue(p, dict(doc, state_hash="sha256:"+"d"*64))
    with ThreadPoolExecutor(2) as workers:
        assert list(workers.map(lambda _: issue(p, doc), range(2))) == [doc, doc]
    assert p.sql("select count(*) from lab_arena_accepted_weight_states where epoch=205") == 1
    p.sql("update muse_reigns set retired_at=now()", owner=True)
    assert p.sql(READ) == result and issue(p, doc) == doc
    with pytest.raises(p.driver.Error):
        p.sql("update muse_reigns set retired_at=null", owner=True)


def test_absent_winner_is_rejected(controller, monkeypatch):
    with pytest.raises(controller.driver.Error):
        prepare(controller, monkeypatch, enrolled=False)


def test_extension_beyond_140_epochs_is_rejected(controller, monkeypatch):
    with pytest.raises(controller.driver.Error):
        prepare(controller, monkeypatch, end=346)


def test_retired_grant_does_not_block_ordinary_state(controller, monkeypatch):
    p = controller
    event, permit, args = prepare(p, monkeypatch)
    grant(p, event, permit)
    p.sql("update muse_reigns set retired_at=clock_timestamp()", owner=True)
    assert p.sql(READ) == {}
    with pytest.raises(p.driver.Error):
        issue(p, weight_state.build_accepted_weight_state(SIGNER, **args, muse_award=permit))
    plain = weight_state.build_accepted_weight_state(SIGNER, **args)
    assert issue(p, plain) == plain and p.sql(READ) == {}


def test_running_native_liability_blocks_only_the_new_award(controller, monkeypatch):
    from tests.lab_arena.ranked_evaluation_vault_postgres_test import SONNET, _claim
    from tests.lab_arena.collection_funding_concentration_pg_test import fund

    p = controller
    event, permit, args = prepare(p, monkeypatch, reserve=100)
    grant(p, event, permit)
    assert p.sql("select public.collection_epoch_liability_v1(205)", owner=True) == 0
    fund(p, 3, "existing-wallet", 20_000_000)
    job = _claim(p, "sha256:" + "d"*64, SONNET)
    assert job
    assert p.sql("select public.collection_epoch_liability_v1(205)", owner=True) > 100
    with pytest.raises(p.driver.Error, match="residual or reserve"):
        issue(p, weight_state.build_accepted_weight_state(SIGNER, **args, muse_award=permit))
    plain = weight_state.build_accepted_weight_state(SIGNER, **args)
    assert issue(p, plain) == plain and p.sql(READ) == {}


@pytest.mark.parametrize("covered", [False, True])
def test_tool_debt_and_service_privileges(controller, monkeypatch, covered):
    from contextlib import closing
    from lab_arena.store import PsycopgTransport
    from lab_arena.tool_market.store import ToolMarketStore
    from tests.tool_market.tool_market_pg_test import World, PROFILE
    from tests.lab_arena.collection_rewards_test import MINER

    p = controller
    for role in ("anon", "authenticated", "service_role", "arena_queue_priority"):
        assert not p.sql("select has_function_privilege(%s,'public.muse_epoch_evidence_v1(bigint)','EXECUTE')",
                         (role,), owner=True)
    for name in ("muse_reigns", "muse_epoch_authorizations"):
        for priv in ("SELECT", "INSERT", "UPDATE", "DELETE"):
            assert not p.sql("select has_table_privilege('lab_arena_service',%s,%s)", (name, priv), owner=True)
    tools = dict(schema_version="leadpoet.tool_market.supplier_allocations.v1",
                 epoch=EPOCH, emission_microusd=100_000_000, allocations_microusd={MINER: 10_000})
    event, permit, args = prepare(p, monkeypatch, tools=tools if covered else None)
    grant(p, event, permit)
    with closing(PsycopgTransport(lambda: p.driver.connect(**p.dsn))) as t:
        store = ToolMarketStore(t)
        store.bind_gamma_source(genesis=GENESIS, netuid=71, service="5"*48, registered_at=1)
        w = World(store)
        w.market._epoch = lambda: 204
        w.miner_key("miner-a", 10_000, miner=MINER)
        _, token = w.buyer()
        assert w.market.call(token, PROFILE)["charge_microusd"] == 11_000
        assert store.has_unallocated(epoch=205)
        if covered:
            assert p.sql(READ)["valuation"] == tools["valuation"]
            doc = weight_state.build_accepted_weight_state(SIGNER, **args, muse_award=permit)
            assert issue(p, doc) == doc
            assert p.sql(READ)["valuation"] == tools["valuation"]
            return
        with pytest.raises(p.driver.Error, match="uncovered tool"):
            issue(p, weight_state.build_accepted_weight_state(SIGNER, **args, muse_award=permit))
        plain = weight_state.build_accepted_weight_state(SIGNER, **args)
        assert issue(p, plain) == plain and store.has_unallocated(epoch=205)
