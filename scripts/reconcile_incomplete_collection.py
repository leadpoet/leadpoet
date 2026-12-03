"""Backfill original incomplete-generator evidence for outstanding provider reservations."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path

from psycopg2.extras import Json

from lab_arena.collection_incomplete import incomplete_generator_proof
from lab_arena.service import S3ObjectStore
from scripts.arena_rds_migration import connect
from scripts.gateway_iam_session import AWS_CLIENT_CONFIG, gateway_iam_session

# These predicates are rechecked at write time, after the immutable object reads.
ELIGIBLE = """
    j.network='finney' AND j.netuid=71 AND j.mode='live' AND j.status='failed'
    AND j.price_microusd=0 AND j.accepted_epoch IS NULL AND j.artifact_sha256 IS NULL
    AND j.finished_at IS NOT NULL AND g.finished_epoch IS NOT NULL AND j.deepline_key_id IS NULL
    AND j.batch_id ~ '^pool-[0-9a-f]{64}$' AND g.incomplete_generator_sha256 IS NULL
    AND EXISTS (SELECT FROM public.collection_registrations en WHERE en.registration_id=j.registration_id
                AND en.miner_hotkey=j.miner_hotkey AND en.mode='live'
                AND en.consent#>>'{body,task_scope}'='sales_sandbox')
    AND EXISTS (SELECT FROM public.collection_unsettled_standing_calls u WHERE u.job_id=j.job_id)
"""


def candidates(db):
    with db, db.cursor() as cur:
        cur.execute("SET TRANSACTION READ ONLY")
        cur.execute("SET LOCAL ROLE lab_arena_owner")
        cur.execute("SET LOCAL statement_timeout='15s'")
        cur.execute(f"""SELECT j.job_id::text,j.batch_id FROM public.collection_jobs j
                        JOIN public.collection_governed_jobs g USING(job_id)
                        WHERE {ELIGIBLE} ORDER BY j.job_id""")
        return list(cur.fetchall())


def record_evidence(db, proofs):
    """Update only the existing operator-owned admission row. Never write a cost or a reward."""
    if not proofs:
        return 0
    with db, db.cursor() as cur:
        cur.execute("SET LOCAL ROLE lab_arena_owner")
        cur.execute("SET LOCAL lock_timeout='5s'")
        cur.execute("SET LOCAL statement_timeout='20s'")
        cur.execute(
            "SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0))"
        )
        cur.execute(
            f"""UPDATE public.collection_governed_jobs g SET incomplete_generator_sha256=x.proof,
                            incomplete_generator_proof_epoch=greatest(
                              (SELECT max(epoch) FROM public.collection_epoch_capacity),
                              (SELECT max(epoch) FROM public.lab_arena_accepted_weight_states
                               WHERE network='finney' AND netuid=71))
                        FROM public.collection_jobs j, jsonb_to_recordset(%s) AS x(job uuid,batch text,proof text)
                        WHERE g.job_id=j.job_id AND x.job=j.job_id AND x.batch=j.batch_id AND {ELIGIBLE}""",
            (Json(proofs),),
        )
        return cur.rowcount


def reconcile(db, objects, *, apply):
    jobs = candidates(db)
    verified = recorded = 0

    def inspect(row):
        job_id, batch = row
        digest = incomplete_generator_proof(objects, batch, job_id)
        return {"job": job_id, "batch": batch, "proof": digest} if digest else None

    with ThreadPoolExecutor(max_workers=6) as reads:
        for start in range(0, len(jobs), 50):
            proofs = [
                proof for proof in reads.map(inspect, jobs[start : start + 50]) if proof
            ]
            verified += len(proofs)
            if apply:
                recorded += record_evidence(db, proofs)
    return {"candidates": len(jobs), "verified": verified, "recorded": recorded}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local-port", type=int, required=True)
    parser.add_argument("--ca-file", type=Path, required=True)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    session = gateway_iam_session(profile="leadpoet-lab")
    objects = S3ObjectStore(
        "leadpoet-attested-v2-artifacts-493765492819",
        client=session.client("s3", config=AWS_CLIENT_CONFIG),
    )
    with closing(connect(args.local_port, args.ca_file, profile="leadpoet-lab")) as db:
        print(reconcile(db, objects, apply=args.apply))


if __name__ == "__main__":
    main()
