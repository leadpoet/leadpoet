"""1059 bounds the statement's history read without changing a single payout.

The statement only ever returns its newest 100 epochs, but before 1059 it
aggregated the miner's entire job history first, calling the per-job payee
function on every row. The bound drops rows that provably cannot reach the
top 100. Every assertion here is the same equivalence: the statement before
1059 and the statement after it are byte-identical.

Three populations are covered -- a miner far past the 100-epoch bound, whose
read is the one that gets bounded; the same miner's reimbursement and settled
usage rows above and below the bound; and a miner with an open logging
finding, whose surviving epochs can reach arbitrarily far back and who must
therefore keep the original unbounded read.
"""

from uuid import uuid4

from psycopg2.extras import Json

from tests.lab_arena.collection_costly_outcome_admission_pg_test import draw
from tests.lab_arena.collection_ordered_fallback_pg_test import install
from tests.lab_arena.collection_settled_usage_credit_pg_test import settled  # noqa: F401
from tests.lab_arena.collection_single_cap_claim_pg_test import current, db, pool  # noqa: F401

CLONES = 140          # Comfortably past the function's own LIMIT 100.
TOP_EPOCH = 900
FINDING_HOTKEY = "5" + "f" * 47


def statement(p, hotkey):
    return p.sql("select public.collection_reward_statement_v1(%s)", (hotkey,), owner=True)


def raw(p):
    return p.driver.connect(**p.dsn)


# The floor the migration computes, read on its own so a test cannot pass
# merely because the bound never engaged.
FLOOR_SQL = """
 select case when %s not in (select miner_hotkey from public.collection_open_logging_findings_v1())
  then (select min(e) from (
         select distinct j.accepted_epoch e from public.collection_jobs j
         where j.miner_hotkey=%s and j.mode='live' and j.status='accepted'
           and j.accepted_epoch is not null
           and (j.deepline_key_id is null
                or exists(select from public.collection_keys k
                          where k.key_id=j.deepline_key_id and k.miner_hotkey=%s))
           and not exists(select from public.collection_forfeited_jobs x
                          where x.job_id=j.job_id and x.miner_hotkey=%s)
         order by 1 desc limit 100) t having count(*)>=100)
  else null::bigint end
"""


def floor(p, hotkey):
    with raw(p) as c, c.cursor() as q:
        q.execute(FLOOR_SQL, (hotkey,) * 4)
        return q.fetchone()[0]


def clone_epochs(p, template_job_id, hotkey, epochs, slot_base):
    """Give `hotkey` one accepted job per epoch, copied from a real job row."""
    with raw(p) as c, c.cursor() as q:
        q.execute("set session_replication_role=replica")
        for offset, epoch in enumerate(epochs):
            q.execute(
                "insert into public.collection_jobs"
                " select r.* from public.collection_jobs t,"
                " lateral jsonb_populate_record(t, jsonb_build_object("
                "   'job_id', %s::uuid,"
                "   'miner_hotkey', %s,"
                "   'slot', %s,"
                "   'collection_day', (t.collection_day - %s),"
                "   'status', 'accepted',"
                "   'accepted_epoch', %s,"
                "   'finished_at', now(),"
                "   'quality', null,"
                "   'price_microusd', 1000,"
                "   'artifact_sha256', 'sha256:' || repeat('a', 64))) r"
                " where t.job_id=%s",
                (str(uuid4()), hotkey, slot_base + offset, offset + 1, epoch, template_job_id),
            )


def weight_states(p, epochs):
    with raw(p) as c, c.cursor() as q:
        q.execute("set session_replication_role=replica")
        for epoch in epochs:
            q.execute(
                "insert into public.lab_arena_accepted_weight_states"
                " (network,netuid,epoch,state_hash,state_doc)"
                " values ('finney',71,%s,%s,%s) on conflict do nothing",
                (epoch, "sha256:%064x" % epoch, Json({
                    "schema_version": "leadpoet.arena.accepted_weight_state.v1",
                    "network": "finney", "genesis_hash": "sha256:" + "d" * 64,
                    "netuid": 71, "epoch": epoch,
                    "valid_from_block": epoch * 360, "valid_until_block": epoch * 360 + 359,
                    "reward_basis": {"quotes_microusd": {},
                                     "valuation": {"emission_microusd": 100000}},
                    "burn_hotkey": "5" + "B" * 47,
                    "issued_at": "2026-12-04T00:00:00Z",
                    "state_hash": "sha256:%064x" % epoch, "signature": "test"})),
            )


def test_bounding_the_history_read_changes_no_statement(settled):
    p, _ = settled
    install(p, 914)
    job, _token = draw(p, "bounded-history")
    hotkey = job["miner_hotkey"]

    # The miner's own accepted history runs far past the 100-epoch window.
    clone_epochs(p, job["job_id"], hotkey, range(TOP_EPOCH - CLONES + 1, TOP_EPOCH + 1), 5000)
    weight_states(p, range(TOP_EPOCH - 10, TOP_EPOCH + 1))

    # Reimbursement and settled-usage rows on both sides of where the bound lands.
    with raw(p) as c, c.cursor() as q:
        q.execute("set session_replication_role=replica")
        q.execute(
            "update public.collection_jobs set status='failed',accepted_epoch=null,"
            " quality='{}'::jsonb,finished_at=now() where job_id=%s", (job["job_id"],))
        for epoch in (TOP_EPOCH - 1, TOP_EPOCH - CLONES - 50):
            q.execute(
                "insert into public.collection_interrupted_reimbursements"
                " (job_id,request_id,source_epoch,miner_hotkey,interruption_sha256,cause,"
                "  cost_microusd,reward_microusd,reward_rate_bps)"
                " values (%s,%s,%s,%s,%s,'CollectionCallError',10,13,13000)",
                (job["job_id"], "generate-%s" % epoch, epoch, hotkey, "sha256:" + "b" * 64))

    before = statement(p, hotkey)
    assert len(before) == 100, "the fixture must exercise the LIMIT, not fall short of it"
    assert before[0]["epoch"] == TOP_EPOCH + 1

    install(p, 1059)
    install(p, 1059)  # A second apply is a no-op.
    # The bound engages and lands on the 100th newest epoch, so the test below
    # is comparing a bounded read against the unbounded one, not two of the same.
    assert floor(p, hotkey) == TOP_EPOCH - 99
    assert statement(p, hotkey) == before

    # A miner with an open logging finding keeps the unbounded read.
    reg, orkey, dlkey = (str(uuid4()) for _ in range(3))
    with raw(p) as c, c.cursor() as q:
        q.execute("set session_replication_role=replica")
        q.execute(
            "insert into public.collection_registrations"
            " (registration_id,miner_hotkey,owner_coldkey,mode,consent)"
            " values (%s,%s,%s,'live','{}'::jsonb)",
            (reg, FINDING_HOTKEY, "5" + "C" * 47))
        for key, provider, mark in ((orkey, "openrouter", "e"), (dlkey, "deepline", "f")):
            q.execute(
                "insert into public.collection_keys (key_id,registration_id,provider,miner_hotkey,"
                " submission_id,daily_cap_microusd,fingerprint,ciphertext_b64)"
                " values (%s,%s,%s,%s,%s,100000,%s,'sealed')",
                (key, reg, provider, FINDING_HOTKEY, "sub-" + key, "sha256:" + mark * 64))
        q.execute(
            "update public.collection_jobs set registration_id=%s,openrouter_key_id=%s,"
            " deepline_key_id=%s where miner_hotkey=%s", (reg, orkey, dlkey, FINDING_HOTKEY))

    # Their epochs are spread wide and only a few carry a signed state, so the
    # surviving 100 reach much further back than their 100th newest job.
    kept = list(range(100, 100 + 300 * 3, 3))
    clone_epochs(p, job["job_id"], FINDING_HOTKEY, kept, 9000)
    with raw(p) as c, c.cursor() as q:
        q.execute("set session_replication_role=replica")
        q.execute("update public.collection_jobs set registration_id=%s,openrouter_key_id=%s,"
                  " deepline_key_id=%s where miner_hotkey=%s", (reg, orkey, dlkey, FINDING_HOTKEY))
        q.execute("select job_id,request_id from public.collection_calls limit 1")
        call_job, call_request = q.fetchone()
        q.execute(
            "insert into public.collection_logging_findings"
            " (job_id,request_id,registration_id,key_id,miner_hotkey,owner_coldkey,fingerprint)"
            " values (%s,%s,%s,%s,%s,%s,%s)",
            (call_job, call_request, reg, dlkey, FINDING_HOTKEY, "5" + "C" * 47,
             "sha256:" + "9" * 64))
    weight_states(p, [epoch + 1 for epoch in kept[::3]])

    assert floor(p, FINDING_HOTKEY) is None, "an open finding must leave the read unbounded"
    bounded = statement(p, FINDING_HOTKEY)
    install(p, 914)  # Restore the unbounded original and compare against it.
    assert statement(p, FINDING_HOTKEY) == bounded
    assert len(bounded) == 100
    # The decisive property: the surviving epochs reach back past this miner's
    # 100th newest job, so any floor derived from their job rows would be wrong.
    assert bounded[-1]["epoch"] < kept[-100] + 1

    install(p, 1059)
    # Permissions are untouched by the replacement.
    assert p.sql("select has_function_privilege('lab_arena_service',%s,'execute')",
                 ("public.collection_reward_statement_v1(text)",))
    assert not p.sql("select has_function_privilege('anon',%s,'execute')",
                     ("public.collection_reward_statement_v1(text)",))
