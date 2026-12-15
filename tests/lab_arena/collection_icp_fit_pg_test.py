"""Exercise the finite study through the installed native allocator and vault RPCs."""
from datetime import datetime, timezone
from hashlib import sha256
from uuid import uuid4

import pytest
from psycopg2.extras import Json

from lab_arena.collection_icp_fit import SOURCE
from lead_order_vault import icp_fit as study
from tests.lab_arena.collection_exhausted_pack_preview_pg_test import admitted, current, db, pool
from tests.lab_arena.collection_logging_forfeit817_postgres_test import _sign as publish_epoch
from tests.lab_arena.collection_ordered_fallback_pg_test import install, select
from tests.lab_arena.collection_v3_governor_pg_test import A, capacity, claim as draw


@pytest.mark.parametrize("after_rate_cutover, fail_after_receipt", [(False, False), (True, False), (False, True)],
                         ids=["enrollment-open", "full-epoch-funded", "paid-interruption"])
def test_governed_icp_claim_dispatch_and_settlement(admitted, after_rate_cutover, fail_after_receipt, monkeypatch, capsys):
    p = admitted
    active_epoch = 205 if after_rate_cutover else 201
    rid, key, hk = str(uuid4()), str(uuid4()), "5" + "A"*47
    token, sealed = "sha256:" + "1"*64, "lov1.fixture"
    envelope_hash = sha256(sealed.encode()).hexdigest()
    pack = study.batch_id()
    bank = [c for c in study.cases() for _ in study.ROUTES]
    models = list(study.ROUTES) * len(study.cases())
    terms = study.manifest()["terms_sha256"]
    def rpc(name, *args):
        return p.sql("select public.collection_" + name + "_v1(" + ",".join(["%s"]*len(args)) + ")", args)
    def claim(expected, *, routes=study.ROUTES, batch=pack, cases=bank, cap=study.CAP):
        return rpc("governed_claim", str(uuid4()), token, batch, "live", SOURCE, Json(cases), Json(models),
                   Json(dict.fromkeys(models, 0)), Json(dict.fromkeys(models, cap)), terms, expected, active_epoch, Json(routes))
    def enroll(secret, grant, keyid, hotkey):
        from lab_arena.collection_pool import POOL_TERMS_BY_RATE
        body = {"task_scope":"sales_sandbox", "terms_sha256":POOL_TERMS_BY_RATE[13000][1], "credentials_sha256":"sha256:"+"3"*64,
                "spend_limit_microusd":10000, "priority":1}
        consent = {"round_id":"finney:71:locked-collection:live", "hotkey":hotkey,
                   "scope":"lab_arena.collection.register.v1", "body":body}
        account = sha256(keyid.encode()).hexdigest()
        creds = {"key_id":keyid, "fingerprint":"sha256:"+account, "ciphertext_b64":secret,
                 "provider_credit":{"account":account, "account_room":10000, "key_room":None,
                                    "observed_at":datetime.now(timezone.utc).isoformat()}}
        result = rpc("register", grant, hotkey, hotkey, "live", Json(consent), 10000, Json(creds), None)
        assert result.get("status") == "enrolled", result

    enroll("legacy-fixture", str(uuid4()), str(uuid4()), "5"+"B"*47)
    if after_rate_cutover:
        # Use the actual 860 gate: three closed funded epochs, their bills, a
        # verified 1.30x grant, and an affordable selected native draw.
        for epoch in (201, 202, 203):
            assert capacity(p, epoch=epoch)
            old_job = draw(p, "cutover-source-" + str(epoch), cost=200, models=(A, A), token=token, epoch=epoch)
            assert p.reserve(old_job, token, "gen", 80) == "reserved"
            p.record(old_job, token, "gen", 30, "gen-" + old_job["job_id"])
            assert p.finish(old_job, token, passed=False, epoch=epoch)["status"] == "accepted"
            publish_epoch((p.driver,p.dsn), epoch + 1, (epoch + 1)*360)
        assert capacity(p, epoch=active_epoch)
        select(p, "cutover-source-203", 1, 0, 200)
        install(p, 860)
        p.sql("DELETE FROM collection_selected_slots WHERE batch_id=%s", (old_job["batch_id"],), owner=True)
    install(p, 861)
    install(p, 862)
    assert p.sql("select count(*) from collection_selected_slots where batch_id=%s", (pack,), owner=True) == 0
    assert claim(None, cases=bank[::-1])["error"] == "batch_changed"
    assert claim(None, cap=501)["error"] == "batch_changed"
    assert claim(None, routes={**study.ROUTES, study.JEV:"typesafe"})["error"] == "invalid_icp_measurement"
    assert claim(None, batch="pool-"+"c"*64)["error"] == "collection_synthetic_scope_required"
    assert claim("*")["error"] == "invalid_icp_measurement"
    assert claim(study.JEV) is None
    p.sql("insert into collection_selected_slots(batch_id,slot,work_rank,draw_cap) values(%s,1,0,500)", (pack,), owner=True)
    assert claim(None) is None
    enroll(sealed, rid, key, hk)
    assert claim(None) == {"model":study.JEV}
    assert claim(study.MINI) is None
    job = claim(study.JEV)
    assert (job["slot"],job["registration_id"],job["budget_microusd"],job["reward_rate_bps"]) == (1,rid,500,13000)
    jid = job["job_id"]
    req = "icp-ICP-s1"
    body_hash = study.request_hashes()[study.JEV, "ICP-s1"]
    boot = str(uuid4())
    def consume(request, route):
        return rpc("consume_vault_call", jid, token, request, body_hash, envelope_hash, hk, study.JEV, route, 50, boot)
    assert rpc("reserve_call", jid, token, req, "openrouter", body_hash, 80)["status"] == "reserved"
    assert consume("icp-ICP-s2",study.ROUTES[study.JEV]) is None
    assert consume(req,"typesafe") is None
    assert consume(req,study.ROUTES[study.JEV])["authorized"]
    assert consume(req,study.ROUTES[study.JEV]) is None
    response_hash, gen = "a"*64, "gen-dec-fixture"
    proof = {"signature":"12"*64, "public_key":"02"+"4"*64, "document":{
        "boot_id":boot,"standing_job":jid,"standing_request":req,"provider":"openrouter",
        "outcome":"response","request_sha256":body_hash,"response_sha256":response_hash,
        "response_status":200,"generation_id":gen}}
    # Receipt signature verification occurs in the attested transport before this RPC.
    rpc("record_vault_call", jid, token, req, response_hash, gen, 9, 200, Json(proof))
    if fail_after_receipt:
        import json
        from types import SimpleNamespace
        from scripts import collection_icp_fit, run_locked_collection

        assert rpc("finish", jid, token, "failed", Json({}), None, active_epoch)["status"] == "failed"
        assert rpc("experiment_costs", pack)[0]["miner_cost_microusd"] == 9
        database = SimpleNamespace(rpc=lambda name, args: rpc(name.removeprefix("collection_").removesuffix("_v1"),
                                                             args["p_batch"]))
        monkeypatch.setattr(run_locked_collection, "evidence_stores", lambda: (database, None))
        capsys.readouterr()
        assert collection_icp_fit.cli(["report"]) == 0
        arm = json.loads(capsys.readouterr().out)["models"][study.JEV]
        assert arm["failed"] == 1 and arm["failed_settled_microusd"] == 9 and not arm["failed_billing_incomplete"]
        assert arm["verified"] == arm["correct"] == arm["verified_call_cost_microusd"] == 0
        assert arm["total_microusd_per_correct"] is None
        return
    quality = {"training_status":"evaluation_only","payment_rule":"verified_actual_cost_v1"}
    with pytest.raises(p.driver.Error, match="verified complete pool work required"):
        rpc("finish", jid,token,"accepted",Json({**quality,"training_status":"accepted"}),"sha256:"+"a"*64,active_epoch)
    assert rpc("finish", jid,token,"accepted",Json(quality),"sha256:"+"a"*64,active_epoch)["status"] == "accepted"
    assert claim(None) is None
