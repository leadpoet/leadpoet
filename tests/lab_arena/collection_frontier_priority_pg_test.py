"""Use the real allocator before and after an operator queue refill."""
from contextlib import closing
from hashlib import sha256
import json
from uuid import uuid4

from psycopg2.extras import Json

from lab_arena.collection_pool import POOL_TERMS_HASH
from scripts.collection_frontier_priority import visit
from tests.lab_arena.collection_frontier_priority_test import QWEN, CAPS, STANDING_ROUTES, pack
from tests.lab_arena.collection_ordered_fallback_pg_test import ordered, select
from tests.lab_arena.collection_provider_credit_pg_test import funded, register, proof
from tests.lab_arena.collection_v3_governor_pg_test import db, gov, pool, digest


def test_native_claim_after_mixed_refill_keeps_signed_cost_and_is_idempotent(ordered, tmp_path):
    p = ordered
    register(p, 1, 1, 5_000_000, proof("frontier-funder", 5_000_000))
    name = "frontier-priority"
    batch = "pool-" + digest(name)
    metadata = pack(QWEN)
    case = metadata["cases"][0]
    cap = CAPS[QWEN]
    doc = tmp_path / "frontier.json"
    doc.write_text(json.dumps({"packs": {batch: metadata}}))
    pin = sha256(doc.read_bytes()).hexdigest()
    for slot in (0, 1):
        select(p, name, slot, 2, cap)
    def claim(expected):
        return p.rpc("governed_claim",str(uuid4()),"sha256:"+digest(str(uuid4())), batch,
                     "live",p.harness,Json([case]*2),Json([QWEN]*2),Json({QWEN:0}),Json({QWEN:cap}),
                     POOL_TERMS_HASH,expected,201,Json({QWEN:STANDING_ROUTES[QWEN].tag}))

    assert claim(None) == {"model": QWEN}
    with closing(p.driver.connect(**p.dsn)) as conn:
        assert visit(conn,doc,pin)["proposed"] == 2
        # A catalogue with a different original case can propose work but cannot publish a rank change.
        different = tmp_path / "different.json"
        different.write_text(json.dumps({"packs": {batch: pack(QWEN, ordinal=411)}}))
        assert visit(conn, different, sha256(different.read_bytes()).hexdigest(), apply=True)["promoted"] == 0
        result = visit(conn,doc,pin,apply=True)
        assert result["promoted"] == 2
        assert visit(conn,doc,pin,apply=True)["promoted"] == 0
    actual = claim(QWEN)
    assert actual["job_id"]
    assert p.sql("select budget_microusd from collection_jobs where job_id=%s",
                 (actual["job_id"],),owner=True) == cap
