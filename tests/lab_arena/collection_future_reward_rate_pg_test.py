from pathlib import Path
from uuid import uuid4
import pytest
from lab_arena.collection_pool import POOL_TERMS_BY_RATE, pool_target_microusd
from tests.lab_arena.collection_v3_governor_pg_test import A, capacity, claim, db, digest, gov, pool
from tests.lab_arena.collection_pool_reward_rate_pg_test import NEW_TERMS


def test_new_rate_respects_prior_signed_grants_and_sealed_jobs(gov):
    p = gov
    tk = "sha256:" + digest("rate")
    assert capacity(p)
    before = claim(p, "inflight", token=tk)
    assert before["reward_rate_bps"] == 15000
    path = Path(__file__).resolve().parents[2] / "scripts/779-standing-signed-reward-rate.sql"
    with p.driver.connect(**p.dsn) as cn, cn.cursor() as cur:
        cur.execute("SET ROLE rate_test_migrator")
        cur.execute(path.read_text())
    assert p.rpc("pool_reward_rate_bps") == 13000
    assert claim(p,"inflight",job=before["job_id"],token=tk) == before
    grandfathered = claim(p,"grandfathered",token=tk)
    assert grandfathered["reward_rate_bps"] == 15000
    args = p.enrollment(1,1,2000000,alter={"terms_sha256":NEW_TERMS})
    assert p.rpc("register",*args)["error"] == "collection_consent_invalid"
    p.register(2,1,2000000,alter={"terms_sha256":POOL_TERMS_BY_RATE[13000][1]})
    new = claim(p,"new-terms",token=tk,cost=1000)
    assert new["reward_rate_bps"] == 13000
    for job,amount in ((before,40),(grandfathered,40),(new,101)):
        assert p.reserve(job,tk,"gen",amount) == "reserved"
        p.record(job,tk,"gen",amount,"gen-"+job["job_id"])
        p.finish(job,tk,passed=False,epoch=201)
        target=p.rpc("batch_jobs",job["batch_id"])[0]["price_microusd"]
        assert target == pool_target_microusd(job,amount)
    assert target == 132


def test_signed_150_grants_cannot_overreserve_at_new_130_rate(gov):
    p = gov
    path = Path(__file__).resolve().parents[2] / "scripts/779-standing-signed-reward-rate.sql"
    with p.driver.connect(**p.dsn) as cn, cn.cursor() as cur:
        cur.execute("SET ROLE rate_test_migrator")
        cur.execute(path.read_text())
    assert capacity(p, amount=1500)
    assert claim(p,"above-signed-capacity",cost=1000) is None
    assert claim(p,"within-signed-capacity",cost=900)["reward_rate_bps"] == 15000
