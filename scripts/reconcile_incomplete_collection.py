"""Backfill original incomplete-generator evidence for outstanding provider reservations."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from uuid import UUID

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


# The owner rechecks these same predicates on the locked row. A completed
# generator, a normal-funded task failure, and independent research never qualify.
STILL_RUNNING = """
    j.network='finney' AND j.netuid=71 AND j.mode='live' AND j.status='running'
    AND j.batch_id ~ '^pool-[0-9a-f]{64}$' AND j.deepline_key_id IS NULL
    AND j.price_microusd=0 AND j.accepted_epoch IS NULL AND j.finished_at IS NULL
    AND j.artifact_sha256 IS NULL AND g.finished_epoch IS NULL AND g.incomplete_generator_sha256 IS NULL
    AND EXISTS (SELECT FROM public.collection_registrations r WHERE r.registration_id=j.registration_id
                AND r.miner_hotkey=j.miner_hotkey AND r.mode='live' AND r.consent#>>'{body,task_scope}'='sales_sandbox')
"""


def reconcile_sealed_running(db, objects, job_ids, *, apply):
    """Finish a lost failure response only when the original generator proved it had stopped."""
    ids = sorted({str(UUID(str(job))) for job in job_ids})
    if not ids or len(ids) > 512:
        raise ValueError("expected between one and 512 distinct original jobs")
    with db, db.cursor() as cur:
        cur.execute("SET TRANSACTION READ ONLY")
        cur.execute("SET LOCAL ROLE lab_arena_owner")
        cur.execute(f"""SELECT j.job_id::text,j.batch_id FROM public.collection_jobs j
                        JOIN public.collection_governed_jobs g USING(job_id)
                        WHERE j.job_id=ANY(%s::uuid[]) AND {STILL_RUNNING}""", (ids,))
        candidates = cur.fetchall()
    proofs = []
    for job, batch in candidates:
        digest = incomplete_generator_proof(objects, batch, job)
        if digest:
            proofs.append(dict(job=job, batch=batch, proof=digest))
    total = dict(candidates=len(candidates), verified=len(proofs), closed=0)
    if not apply or not proofs:
        return total
    # Only a private, verified terminal interruption permits this owner operation.
    # The service's scoped authenticated finish still owns all ordinary worker outcomes.
    with db, db.cursor() as cur:
        cur.execute("SET LOCAL ROLE lab_arena_owner")
        cur.execute("SET LOCAL lock_timeout='5s'")
        cur.execute("SET LOCAL statement_timeout='20s'")
        cur.execute("SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0))")
        cur.execute(f"""WITH eligible AS (
            SELECT j.job_id,x.proof,g.budget_epoch FROM public.collection_jobs j
            JOIN public.collection_governed_jobs g USING(job_id)
            JOIN jsonb_to_recordset(%s) AS x(job uuid,batch text,proof text) ON (j.job_id,j.batch_id)=(x.job,x.batch)
            WHERE {STILL_RUNNING}
            AND x.proof ~ '^sha256:[0-9a-f]{{64}}$' FOR UPDATE OF j,g
        ), closed AS (
            UPDATE public.collection_jobs j SET status='failed',finished_at=clock_timestamp(),quality='{{}}'
            FROM eligible e WHERE j.job_id=e.job_id AND j.status='running'
            RETURNING j.job_id,e.proof,e.budget_epoch
        )
        UPDATE public.collection_governed_jobs g SET finished_epoch=greatest(c.budget_epoch,(SELECT max(epoch) FROM public.collection_epoch_capacity)),
            incomplete_generator_sha256=c.proof,
            incomplete_generator_proof_epoch=greatest(c.budget_epoch,(SELECT max(epoch) FROM public.collection_epoch_capacity),
                (SELECT max(epoch) FROM public.lab_arena_accepted_weight_states WHERE network='finney' AND netuid=71))
        FROM closed c WHERE g.job_id=c.job_id""", (Json(proofs),))
        total["closed"] = cur.rowcount
    return total


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local-port", type=int, required=True)
    parser.add_argument("--ca-file", type=Path, required=True)
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--sealed-running-job", action="append", type=UUID,
                        help="Check an exact standing lease whose original failure response was lost")
    args = parser.parse_args()
    session = gateway_iam_session(profile="leadpoet-lab")
    objects = S3ObjectStore(
        "leadpoet-attested-v2-artifacts-493765492819",
        client=session.client("s3", config=AWS_CLIENT_CONFIG),
    )
    with closing(connect(args.local_port, args.ca_file, profile="leadpoet-lab")) as db:
        if args.sealed_running_job:
            print(reconcile_sealed_running(db, objects, args.sealed_running_job, apply=args.apply))
        else:
            print(reconcile(db, objects, apply=args.apply))


if __name__ == "__main__":
    main()
