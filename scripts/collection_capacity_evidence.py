"""Read settled capacity witnesses for the existing collection operator. This module issues no assignments."""

from __future__ import annotations

from collections import defaultdict
from hashlib import file_digest
import json
from zipfile import ZipFile

from lab_arena.collection_pool import MAX_REWARD_RATE_BPS, MIN_REWARD_RATE_BPS


def funded_witnesses(cursor, tier, since):
    """Read every viable closed group. Newly completed jobs can still be awaiting export."""
    cursor.execute(
        "select anchor_at,job_ids::text[] from public.collection_worker_cohorts_v1(%s,%s) order by anchor_at",
        (tier, since),
    )
    witnesses = [(at.isoformat(), ids) for at, ids in cursor]
    return witnesses, original_bills(cursor, witnesses)


def original_bills(cursor, witnesses):
    ids = sorted({j for _, group in witnesses for j in group})
    if not ids:
        return {}
    cursor.execute(
        """select j.job_id::text,j.batch_id,j.scenario_id,j.status,j.artifact_sha256,
        j.quality->>'training_status',j.reward_rate_bps,j.price_microusd,
        count(c.request_id),count(r.cost_microusd),coalesce(sum(r.cost_microusd),0)::numeric,
        count(c.request_id) filter(where r.cost_microusd is null and u.request_id is null)
        from public.collection_jobs j left join public.collection_calls c
          on c.job_id=j.job_id and c.key_id is not null
        left join public.collection_call_receipts r on(r.job_id,r.request_id)=(c.job_id,c.request_id)
        left join public.collection_unsettled_standing_calls u on(u.job_id,u.request_id)=(c.job_id,c.request_id)
        where j.job_id=any(%s::uuid[]) group by j.job_id""",
        (ids,),
    )
    ledger = {}
    for (
        job,
        batch,
        case,
        status,
        artifact,
        grade,
        rate,
        target,
        calls,
        priced,
        cost,
        missing_hold,
    ) in cursor:
        if not calls or missing_hold:
            raise ValueError("funded witness has a missing billing reservation")
        if status == "accepted":
            if (
                not artifact
                or grade not in ("accepted", "code_rejected")
                or not MIN_REWARD_RATE_BPS <= rate <= MAX_REWARD_RATE_BPS
                or calls != priced
                or cost <= 0
                or target != (int(cost) * rate + 9999) // 10000
            ):
                raise ValueError(
                    "funded witness does not match original costs and signed reward"
                )
        elif status not in ("failed", "rejected") or target != 0:
            raise ValueError("unfinished or incorrectly priced capacity witness")
        ledger[job] = [batch, case, status, artifact, grade, int(cost), target]
    if set(ledger) != set(ids):
        raise ValueError("incomplete funding evidence")
    return ledger


def published_witness(witnesses, ledger, index, directory):
    """Select the most fully published real cohort, then check the original ZIPs and paid rows."""
    best = None
    for at, ids in witnesses:
        present = []
        paid = 0
        for j in ids:
            batch, case, status, *_ = ledger[j]
            entry = index.get(batch, {}).get(case, {})
            if status == "accepted":
                paid += 1
                if j in entry.get("released", ()) and j not in entry.get("held", {}):
                    present.append(j)
        if (
            paid
            and len(present) * 100 >= 90 * paid
            and (best is None or len(present) > len(best[2]))
        ):
            best = at, ids, present, paid
    if best is None:
        return None
    at, ids, present, paid = best
    by_zip = defaultdict(list)
    for j in present:
        batch, case, *_ = ledger[j]
        entry = index[batch][case]
        by_zip[(batch, entry["file"], entry["archive_sha256"])].append(j)
    for (batch, file, digest), jobs in by_zip.items():
        path = directory / batch / file
        if path.parent != directory / batch:
            raise ValueError("invalid capacity archive path")
        with path.open("rb") as stream:
            if file_digest(stream, "sha256").hexdigest() != digest:
                raise ValueError("capacity archive hash mismatch")
            stream.seek(0)
            with ZipFile(stream) as archive:
                for j in jobs:
                    row = json.loads(archive.read("trajectories/" + j + ".jsonl"))
                    _, case, _, _, grade, cost, target = ledger[j]
                    if (
                        row["run_id"] != j
                        or row["batch_id"] != batch
                        or row["scenario_id"] != case
                        or row["verified_complete"] is not True
                        or row["verified_task_pass"] is not (grade == "accepted")
                        or row["miner_cost_microusd"] != cost
                        or row["earned_target_microusd"] != target
                    ):
                        raise ValueError("capacity archive differs from paid evidence")
    return dict(
        anchor=at, cohort=len(ids), paid=paid, released=len(present), original_jobs=ids
    )
