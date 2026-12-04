"""Exercise the finite study through the installed native allocator and vault RPCs."""
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from uuid import uuid4

import pytest
from psycopg2.extras import Json

from lab_arena.collection_icp_fit import SOURCE
from lead_order_vault import icp_fit as study
from tests.lab_arena.queue_priority_operator_postgres_test import priority_database, _create_operator_role


def test_governed_icp_claim_dispatch_and_settlement(priority_database):
    p = priority_database
    scripts = Path(__file__).resolve().parents[2] / "scripts"
    _create_operator_role(p)
    # Match the deployed 855 allocator, including the concurrent index migrations.
    migrations = (774, 776, 777, 778, 779, 780, 782, 783, 786, 787, 788, 789, 790, 791, 792,
                  793, 794, 795, 797, 798, 803, 804, 805, 806, 807, 808, 809, 810, 775, 799, 800,
                  811, 812, 813, 814, 815, 816, 817, 818, 819, 820, 822, 823, 827, 828, 830,
                  833, 824, 826, 829, 831, 834, 835, 836, 837, 853, 843, 854, 855, 859)
    with p.driver.connect(**p.dsn) as conn:
        conn.autocommit = True
        with conn.cursor() as cur:
            cur.execute("set role rate_test_migrator")
            for number in migrations:
                cur.execute(next(scripts.glob(f"{number}-*.sql")).read_text(encoding="utf-8"))
            cur.execute("reset role")
            # Synthetic fixture stands in for an already finalized chain cutover.
            cur.execute("set session_replication_role=replica")
            cur.execute("insert into collection_reward_cutover(network,netuid,first_epoch,pilot_evidence) values('finney',71,101,'{}')")
            cur.execute("set session_replication_role=origin")
    p.sql("insert into collection_pool_activation(singleton) values(true)", owner=True)
    p.sql("insert into collection_epoch_capacity values(201,72360,%s,10000000,'{}',now())", ("0x"+"3"*64,), owner=True)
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
                   Json(dict.fromkeys(models, 0)), Json(dict.fromkeys(models, cap)), terms, expected, 201, Json(routes))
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
    with p.driver.connect(**p.dsn) as conn, conn.cursor() as cur:
        cur.execute("set role rate_test_migrator")
        for number in (860,861,861):
            cur.execute(next(scripts.glob(f"{number}-*.sql")).read_text(encoding="utf-8"))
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
    quality = {"training_status":"evaluation_only","payment_rule":"verified_actual_cost_v1"}
    with pytest.raises(p.driver.Error, match="verified complete pool work required"):
        rpc("finish", jid,token,"accepted",Json({**quality,"training_status":"accepted"}),"sha256:"+"a"*64,201)
    assert rpc("finish", jid,token,"accepted",Json(quality),"sha256:"+"a"*64,201)["status"] == "accepted"
    assert claim(None) is None
