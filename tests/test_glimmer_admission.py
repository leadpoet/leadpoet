"""Public HTTP entry to disposable Postgres. No miner keys, external host or model execution."""
from contextlib import closing
from types import SimpleNamespace
import time

from bittensor_wallet import Keypair
from fastapi.testclient import TestClient
import pytest

from lab_arena import glimmer_program as program, signing, store
from lab_arena.api import create_app
from lab_arena.chain import ArenaChainError, MetagraphSnapshot
from lab_arena.wiring import ChainReadsAdapter
from leadpoet_canonical import muse_rewards
from tools.miner_training import registration, screen
from tests.lab_arena.collection_funding_concentration_pg_test import (  # noqa: F401
    current, db, funding, install, pool, ranked_pool,
)


def test_default_offline_cannot_consume_half_open_state(monkeypatch):
    client = TestClient(create_app(SimpleNamespace()))
    got = client.get("/arena/v1/glimmer/status")
    assert got.status_code == 200 and got.json() == program.status()
    assert not got.json()["entries_open"] and got.json()["emission_bps"] == 0
    assert got.headers["cache-control"] == "no-store"
    assert client.post("/arena/v1/glimmer/commit", json={}).status_code == 409
    monkeypatch.setattr(program, "RELEASE", {"round_id":"abc"})
    with pytest.raises(ValueError):
        program.status()


def test_real_commitment_boundary(funding,monkeypatch):
    p=funding
    install(p,1274)
    now=int(time.time())
    keys=[Keypair.create_from_uri("//"+x)for x in ("Alice","Bob","Charlie","Dave","Eve","Ferdie")]
    hot,owner=keys[2],keys[3]
    gateway=signing.LocalSigner.generate()
    monkeypatch.setattr(program,"GATEWAY_PUBLIC_KEY_DER",gateway.public_key_der)
    monkeypatch.setattr(registration,"SOURCE_PUBLIC_KEY_DER",signing.LocalSigner.generate().public_key_der)
    monkeypatch.setattr(muse_rewards,"REVIEWER_PUBLIC_KEY_DER",signing.LocalSigner.generate().public_key_der)
    manifest={k:screen.canonical(k)for k in program.REQUIRED}
    manifest["build"]=screen.build_digest()
    round_=dict(round_id="fixture",previous="a"*64,parent="b"*64,reference="c"*64,opens=now-10,
                closes=now+300,terms_sha256=screen.canonical(program.TERMS),manifest_sha256=screen.canonical(manifest))
    monkeypatch.setattr(program,"MANIFEST",manifest)
    monkeypatch.setattr(program,"RELEASE",round_)
    pin=screen.canonical(round_)
    p.sql("insert into public.muse_round_authority values (%s,%s,%s,%s,null)",
          ("fixture",pin,round_["opens"],round_["closes"]),owner=True)
    def register(which=1,wallet=hot,h="d"):
        terms=dict(round_id="fixture",release_sha256=pin,previous="a"*64,parent="b"*64,reference="c"*64,
                   commitment=h*64,hotkey=wallet.ss58_address,owner=owner.ss58_address,uid=which)
        return registration.consent(wallet,terms)
    graph=MetagraphSnapshot(netuid=71,block_number=888,block_hash="0x"+"1"*64,
             hotkeys=tuple(keys[i].ss58_address for i in [0,2,4]),coldkeys=tuple(keys[i].ss58_address for i in [1,3,3]),
             stake=(111.,2.,1.),validator_permit=(True,False,False))
    def metagraph(*,finalized,refresh):
        assert finalized and refresh
        return graph
    with closing(store.PsycopgTransport(lambda:p.driver.connect(**p.dsn))) as conn:
        service=SimpleNamespace(_store=store.ArenaStore(conn),_config=SimpleNamespace(
            mode='live',chain=ChainReadsAdapter(SimpleNamespace(metagraph=metagraph))),_chain_scope=lambda:("finney",71),
            _reward_signer=lambda:gateway)
        client=TestClient(create_app(service))
        url="/arena/v1/glimmer/commit"
        status="/arena/v1/glimmer/status"
        recovery="/arena/v1/glimmer/receipt"
        msg=register()
        with monkeypatch.context() as patch:
            def offline(**kwargs):
                raise ArenaChainError("internal only")
            patch.setattr(service._config.chain._chain, "metagraph", offline)
            no_chain = client.post(url, json=msg)
            assert no_chain.status_code == 503 and "internal only" not in no_chain.text
        assert client.get(status).json() == program.status()
        p.sql("delete from public.muse_round_authority where round_id='fixture'",owner=True)
        assert not client.get(status).json()["entries_open"]
        p.sql("insert into public.muse_round_authority values (%s,%s,%s,%s,null)",
              ("fixture",pin,round_["opens"],round_["closes"]),owner=True)
        p.sql("update public.muse_round_authority set stopped_at=now()",owner=True)
        assert not client.get(status).json()["entries_open"]
        p.sql("update public.muse_round_authority set stopped_at=null",owner=True)
        with monkeypatch.context() as patch:
            patch.setattr(service,"_reward_signer",lambda: signing.LocalSigner.generate())
            assert not client.get(status).json()["entries_open"]
        with monkeypatch.context() as patch:
            patch.setattr(service._store,"require_service_role",lambda: (_ for _ in ()).throw(store.ArenaRoleError("fixture")))
            assert not client.get(status).json()["entries_open"]
            assert client.post(url,json=msg).status_code != 200
        assert client.post(recovery,json=msg).status_code == 404
        assert client.post(url,json={**msg,"consent":"0"*128}).status_code==400
        assert client.post(url,json=register(2)).status_code==403
        assert client.post(url,json={**msg,"data":"arbitrary"}).status_code==400
        assert client.post(url,json=register(0+1,keys[0])).status_code==403
        receipt=client.post(url,json=msg)
        assert receipt.status_code==200, receipt.text
        proof=program.verify_receipt(receipt.json(),msg["terms"])
        with pytest.raises(ValueError):
            program.verify_receipt(proof,dict(msg["terms"],uid=2))
        assert client.post(url,json=msg).json()[program.RECEIPT]==proof[program.RECEIPT]
        assert client.post(url,json=register(1,h="e")).status_code==409
        assert client.post(url,json=register(2,keys[4],"f")).status_code==409
        assert p.sql("select count(*) from public.muse_signed_entries",owner=True)==1
        for role in ("authenticated","service_role","anon","lab_arena_service"):
            assert not p.sql("select has_table_privilege(%s,'public.muse_signed_entries','INSERT,UPDATE,DELETE,SELECT')",
                      (role,),owner=True)
        p.sql("insert into public.muse_signed_entries "
              "select 'fixture','item'||i,'owner'||i,i+10,lpad(i::text,64,'0'),'{}','{}' "
              "from generate_series(1,7) i",owner=True)
        assert not client.get(status).json()["entries_open"]
        p.sql("delete from public.muse_signed_entries where uid>10",owner=True)
        assert client.get(status).json()["entries_open"]
        monkeypatch.setattr(program,"time",SimpleNamespace(time=lambda:now+300))
        assert client.post(url,json=msg).status_code==409

        with monkeypatch.context() as patch:
            patch.setattr(service._config.chain, "metagraph", lambda **kw: pytest.fail("unexpected refresh"))
            patch.setattr(service._store, "glimmer_commit", lambda *a: pytest.fail("new commitment"))
            recovered=client.post(recovery,json=msg)
            assert recovered.status_code == 200
            assert recovered.headers["cache-control"] == "no-store"
            assert program.verify_receipt(recovered.json(), msg["terms"])[program.RECEIPT] == proof[program.RECEIPT]
            assert client.post(recovery,json=register(h="e")).status_code==404
            assert client.post(recovery,json={**msg,"consent":"0"*128}).status_code==400
            assert client.post(recovery,json={**msg,"other":"file"}).status_code==400
            # Even a corrupt store result must never reach the signing operation.
            original = service._store.glimmer_receipt(msg)
            patch.setattr(gateway, "sign", lambda *_: pytest.fail("signed a corrupt readback"))
            for invalid in (dict(original, original=register(h="e")),
                            dict(original, receipt=dict(original["receipt"], block=-1)),
                            dict(original, receipt=dict(original["receipt"], commitment="0"*64)),
                            dict(original, receipt=dict(original["receipt"], accepted_at=now+301))):
                patch.setattr(service._store, "glimmer_receipt", lambda req: invalid)
                assert client.post(recovery, json=msg).status_code == 503
        assert p.sql("select count(*) from public.muse_signed_entries",owner=True)==1


def test_public_settlement_scope():
    app=TestClient(create_app(SimpleNamespace(public_muse_settlement=lambda epoch:dict(epoch=epoch))))
    path="/arena/v1/glimmer/settlement/"
    for value in (0,2**63-3):
        got=app.get(path+str(value))
        assert got.status_code==200 and got.json()=={"epoch":value}
        assert got.headers["cache-control"]=="no-store"
    for value in ("-1",str(2**63-2),"x","3.5"):
        assert app.get(path+value).status_code==422


def test_freeze_requires_cutoff_and_serializes_with_commits(funding):
    p = funding
    install(p, 1274)
    pin = "f" * 64
    now = int(time.time())
    p.sql("insert into public.muse_round_authority(round_id,release_sha256,opens,closes) values('epoch',%s,%s,%s)",
          (pin, now-60, now+60), owner=True)
    call = "select public.muse_freeze_roster_v1(%s)"
    with pytest.raises(p.driver.Error, match="cutoff"):
        p.sql(call, (pin,))
    p.sql("update public.muse_round_authority set closes=%s", (now-2,), owner=True)
    # A transaction that has taken the admission lock cannot be overtaken by the snapshot.
    with closing(p.driver.connect(**p.dsn)) as writer, writer.cursor() as w:
        w.execute("select round_id from public.muse_round_authority for update")
        with closing(p.driver.connect(**p.dsn)) as fetch, fetch.cursor() as q:
            q.execute("set local role lab_arena_service")
            q.execute("set local statement_timeout='100ms'")
            with pytest.raises(p.driver.errors.QueryCanceled):
                q.execute(call, (pin,))
        writer.commit()
    frozen = p.sql(call, (pin,))
    assert frozen["release_sha256"] == pin and frozen["frozen_at"] and frozen["count"] == 0
    assert p.sql(call, (pin,)) == frozen
    for role in ("anon", "authenticated", "service_role", "lab_arena_service"):
        for rpc in ("muse_freeze_roster_v1(text)", "muse_receipt_v1(jsonb)",
                    "muse_registration_open_v1(text,text,bigint,bigint)"):
            assert p.sql("select has_function_privilege(%s,%s,'EXECUTE')", (role, "public." + rpc),
                         owner=True) is (role == "lab_arena_service")
