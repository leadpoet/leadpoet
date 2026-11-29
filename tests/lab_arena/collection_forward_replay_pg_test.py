"""A recovered completion earns its original rate in an open epoch exactly once."""

from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import pytest
from psycopg2.extras import Json

from tests.lab_arena.collection_v3_governor_pg_test import (
    capacity,
    claim,
    db,
    digest,
    gov,
    pool,
)


def test_replay_preserves_closed_quotes_and_assignment(gov):
    p = gov
    assert capacity(p, epoch=201)
    token = "sha256:" + digest("lease")
    job = claim(p, "replay", token=token, epoch=201)
    jid = job["job_id"]
    assert p.reserve(job, token, "first", 100) == "reserved"
    p.record(job, token, "first", 80, "gen-original")
    source, manifest = [
        "sha256:" + digest(x) for x in ("original-interruption", "native-manifest")
    ]
    p.rpc("finish", jid, token, "failed", Json({}), source, 201)
    prior = p.rpc("reward_quotes", 202)
    assert capacity(p, epoch=202)
    sql = (
        Path(__file__).resolve().parents[2]
        / "scripts/785-standing-verified-finalization.sql"
    )
    with p.driver.connect(**p.dsn) as conn, conn.cursor() as cur:
        cur.execute("SET ROLE rate_test_migrator")
        cur.execute(sql.read_text())
    insert = """insert into public.collection_verified_finalizations
        (job_id,interruption_sha256,manifest_sha256,training_status,source_epoch,target_microusd)
        values (%s,%s,%s,'accepted',%s,%s) on conflict (job_id) do nothing"""
    args = (jid, source, manifest, 202, 120)
    with pytest.raises(p.driver.Error):
        p.sql(insert, args)
    for invalid in [
        (jid, source, manifest, 201, 120),
        (jid, source, manifest, 202, 119),
        (jid, manifest, source, 202, 120),
    ]:
        with pytest.raises(p.driver.Error):
            p.sql(insert, invalid, owner=True)
    with ThreadPoolExecutor(2) as threads:
        list(threads.map(lambda _: p.sql(insert, args, owner=True), range(2)))
    p.sql(insert, args, owner=True)
    assert p.rpc("reward_quotes", 202) == prior
    earned = p.rpc("reward_quotes", 203)
    assert earned["job_count"] == 1 and earned["quotes_microusd"] == {
        job["miner_hotkey"]: 120
    }
    assert p.rpc("epoch_liability", 202) == 120
    assert p.rpc("batch_jobs", job["batch_id"])[0]["artifact_sha256"] == manifest
    assert (
        p.sql(
            "select count(*) from public.collection_calls where job_id=%s",
            (jid,),
            owner=True,
        )
        == 1
    )
    with pytest.raises(p.driver.Error):
        p.sql(
            "delete from public.collection_verified_finalizations where job_id=%s",
            (jid,),
            owner=True,
        )
