"""Save one matched study's delivered replies for Poet's importer. Reads the ledger and private store, changes nothing.

    python -m scripts.export_sales_study fresh-code-832 --inputs <experiment inputs>
                                         --environment-file <file> --out <new private file>

For approved Opus studies, use --opus-accounting-out instead of --out. Add --opus-pilot to read
only the two opening artifacts. Independently read the ledger in authorized operator custody with read_opus_ledger.
Unresolved slots block scoring. Never infer permission or downstream payment from the recorded price.

Standard export has one JSON line for each finished job: its assignment, status and saved exchanges, with the exact provider response, its
settled charge and its time. Every exchange is checked against the vault's signature, the job and the request this
study registered. The file holds model replies: keep it private. Only counts are printed.

The command reads its database and store configuration from the environment file alone. The vault comes from the shipped deployment.json and is
proved over the network, through its own address and Base, before anything is read. Run this on the gateway host: a vault
boot whose TLS key is not pinned also needs the dstack verifier there.
"""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import re

from lab_arena import collection_sales_workflows as sales
from lab_arena.collection_journal import WorkflowJournal
from lab_arena.collection_workflow import read_artifact
from lead_order_vault import trust

NEEDED = ("LAB_ARENA_SUPABASE_URL", "LAB_ARENA_SERVICE_KEY", "LAB_ARENA_BUCKET")
LIMIT = 16 << 20


# Owner-side readback of one reviewed batch. No funding keys or credentials are
# projected. The indexed global generation check reveals only a boolean.
OPUS_LEDGER = """
SELECT j.job_id::text AS job_id,j.batch_id,j.slot,j.attempt,j.scenario_id,j.model,
       j.harness_commit,j.mode,j.budget_microusd,j.price_microusd,j.reward_rate_bps,j.status,
       j.miner_hotkey,j.artifact_sha256,j.created_at,j.finished_at,
       c.request_id,c.provider,c.request_hash AS request_sha256,c.reserved_microusd,
       (c.key_id=j.openrouter_key_id AND k.registration_id=j.registration_id
        AND k.miner_hotkey=j.miner_hotkey AND k.provider='openrouter') AS funding_bound,
       r.response_hash AS response_sha256,r.http_status,r.provider_id,r.cost_microusd,
       CASE WHEN r.provider_id IS NULL THEN false ELSE
         (SELECT count(*)=1 FROM public.collection_call_receipts other
          WHERE other.provider_id=r.provider_id) END AS generation_unique
FROM public.collection_jobs j
LEFT JOIN public.collection_calls c ON c.job_id=j.job_id
LEFT JOIN public.collection_keys k ON k.key_id=c.key_id
LEFT JOIN public.collection_call_receipts r ON (r.job_id,r.request_id)=(c.job_id,c.request_id)
WHERE j.batch_id=%s AND j.network='finney' AND j.netuid=71 AND j.mode='live'
  AND j.slot>=0 AND j.slot<%s
ORDER BY j.slot,j.attempt,c.request_id
"""


def _opus_ledger_scope(study, study_name, pilot):
    from lab_arena.collection_sales_studies import OPUS_COMPARISONS, STUDIES, approved_opus_batch
    from lab_arena import ranked_campaign as ranked

    sales._require(study_name in OPUS_COMPARISONS and study._study == study_name,
                   "not a registered Opus comparison")
    pins = STUDIES[study_name]
    batch, = pins["batches"]
    sales._require(approved_opus_batch(batch, ranked.OPUS_56), "Opus batch is not approved")
    slots = sorted((slot["slot"], key, slot) for key, slot in study._slots.items())
    sales._require(len(slots) == pins["batches"][batch]
                   and all(i == n and slot["batch_id"] == batch for n, (i, _, slot) in enumerate(slots)),
                   "Opus slots differ from the registered batch")
    if pilot:
        sales._require(len(slots) >= 2, "missing Opus canaries")
        slots = slots[:2]
    return batch, slots


def opus_ledger_rows(study, study_name, rows, *, pilot=False):
    """Validate owner-read call rows against registered slots and recorded price.

    This projection supplements the separately signature-checked artifact.
    It neither authenticates an artifact nor authorizes any action.
    """
    batch, slots = _opus_ledger_scope(study, study_name, pilot)
    from lab_arena.collection_sales_studies import opus_caps
    caps = opus_caps(study_name)
    by_slot, jobs, generations = {}, {}, set()
    for row in rows:
        i = row["slot"]
        sales._require(type(i) is int and 0 <= i < len(slots) and row["batch_id"] == batch,
                       "foreign Opus ledger slot")
        expected = slots[i][2]
        fields = ("batch_id", "slot", "scenario_id", "model", "budget_microusd", "attempt",
                  "harness_commit", "mode")
        sales._require(all(type(row.get(k)) is type(expected[k]) and row[k] == expected[k] for k in fields)
                       and type(row.get("job_id")) is str and row["job_id"]
                       and type(row.get("miner_hotkey")) is str and row["miner_hotkey"]
                       and type(row.get("reward_rate_bps")) is int and row["reward_rate_bps"] == 13000
                       and expected["price_microusd"] == 0,
                       "Opus ledger job differs from registered slot")
        job = row["job_id"]
        sales._require(job not in jobs or jobs[job] == i, "duplicate Opus ledger job")
        jobs[job] = i
        items = by_slot.setdefault(i, [])
        sales._require(len(items) < len(caps), "repeated Opus attempt or call")
        if items:
            binding = (*fields, "job_id", "reward_rate_bps", "miner_hotkey", "artifact_sha256", "status",
                       "price_microusd", "created_at", "finished_at")
            sales._require(all(type(row.get(k)) is type(items[0].get(k)) and row.get(k) == items[0].get(k)
                               for k in binding), "Opus job changed between calls")
        items.append(row)
        generation = row.get("provider_id")
        if generation is not None:
            sales._require(type(generation) is str and generation and generation not in generations
                           and row.get("generation_unique") is True, "ambiguous Opus generation")
            generations.add(generation)

    def hash_ok(value):
        return type(value) is str and re.fullmatch("[0-9a-f]{64}", value) is not None

    out = []
    for i, assignment, expected in slots:
        items = by_slot.get(i)
        if not items:
            out.append(dict(assignment=assignment, status="unresolved", ledger=None,
                            integrity=dict(job_bound=False, call_bound=False, priced=False)))
            continue
        row = items[0]
        call_bound = all(c.get("request_id") == f"eval-{n}" and c.get("provider") == "openrouter"
                         and c.get("funding_bound") is True and hash_ok(c.get("request_sha256"))
                         for n, c in enumerate(items))
        priced = (expected["budget_microusd"] == sum(caps)
                  and all(type(c.get("reserved_microusd")) is int and type(c.get("cost_microusd")) is int
                          and 0 < c["cost_microusd"] <= c["reserved_microusd"] <= caps[n]
                          for n, c in enumerate(items)))
        cost = sum(c["cost_microusd"] for c in items) if priced else None
        price = row.get("price_microusd")
        price_bound = (priced and type(price) is int
                       and price == (cost * row["reward_rate_bps"] + 9999) // 10000)
        accepted = (row.get("status") == "accepted" and type(row.get("artifact_sha256")) is str
                    and re.fullmatch(r"sha256:[0-9a-f]{64}", row["artifact_sha256"]) is not None
                    and all(c.get("http_status") == 200 and hash_ok(c.get("response_sha256"))
                            and type(c.get("provider_id")) is str
                            and re.fullmatch("[A-Za-z0-9][A-Za-z0-9._:-]{0,199}", c["provider_id"])
                            and c.get("generation_unique") is True for c in items))
        integrity = dict(job_bound=True, call_bound=call_bound, priced=priced,
                         price_bound=price_bound, accepted=accepted)
        if not (call_bound and priced and price_bound and accepted):
            out.append(dict(assignment=assignment, status="unresolved", ledger=None, integrity=integrity))
            continue
        calls = [{k: c[k] for k in ("job_id", "request_id", "request_sha256", "response_sha256",
                                    "http_status", "provider_id", "reserved_microusd", "cost_microusd")}
                 for c in items]
        ledger = calls[0] if len(caps) == 1 else dict(calls=calls, cost_microusd=cost)
        binding = {k: row[k] for k in (*fields, "job_id", "miner_hotkey", "artifact_sha256", "reward_rate_bps")}
        binding.update(original_price_microusd=expected["price_microusd"], recorded_price_microusd=price)
        created, finished = row.get("created_at"), row.get("finished_at")
        timing = None
        if created is not None and finished is not None and finished >= created:
            timing = dict(created_at=created.isoformat(), finished_at=finished.isoformat(),
                          elapsed_ms=int((finished-created).total_seconds()*1000),
                          source="native_job_created_to_finished")
        out.append(dict(assignment=assignment, status="verified", ledger=ledger, job_binding=binding,
                        job_timing=timing, integrity=integrity))
    return out


def read_opus_ledger(study, study_name, port, ca_file, *, pilot=False):
    """Owner-executed read-only snapshot using the existing operator connection."""
    from contextlib import closing
    from scripts.arena_rds_migration import connect

    batch, slots = _opus_ledger_scope(study, study_name, pilot)
    with closing(connect(port, ca_file)) as db:
        with db.cursor() as cursor:
            cursor.execute("BEGIN ISOLATION LEVEL REPEATABLE READ READ ONLY")
            cursor.execute("SET LOCAL lock_timeout='2s'")
            cursor.execute("SET LOCAL statement_timeout='10s'")
            cursor.execute("SELECT current_setting('transaction_read_only')")
            if cursor.fetchone()[0] != "on":
                raise ValueError("read-only connection required")
            cursor.execute(OPUS_LEDGER, (batch, len(slots)))
            names = [field.name for field in cursor.description]
            rows = []
            for values in cursor:
                sales._require(len(values) == len(names), "invalid Opus ledger projection")
                rows.append(dict(zip(names, values)))
    return opus_ledger_rows(study, study_name, rows, pilot=pilot)


def saved(objects, job, depth):
    """[(exchange, milliseconds)] of one job: from its artifact, or from its journal when it failed on the way."""
    if job["status"] == "accepted":
        doc = read_artifact(objects, job["batch_id"], job["job_id"], "sales-evaluation",
                            {"sha256": job["artifact_sha256"]}, LIMIT)
        sales._require((doc["job_id"], doc["slot"]) == (job["job_id"], job["slot"])
                       and len(doc["exchanges"]) == len(doc["latency_ms"]), "artifact differs from its job")
        return list(zip(doc["exchanges"], doc["latency_ms"]))
    journal, out = WorkflowJournal(objects, job["batch_id"], job["job_id"]), []
    for index in range(depth):
        kind = f"sales-turn-{index}"
        if objects.get_optional_bounded(f"collection/{job['batch_id']}/{job['job_id']}/saved/{kind}.json", 8192) is None:
            break
        doc = journal._read_saved(kind)
        charge = doc["exchange"]["cost_microusd"]
        if doc["status"] != 200 or "vault_receipt" not in doc["exchange"] or type(charge) is not int or charge <= 0:
            break  # An error page or an unsigned reply is not a reply. The importer records the turn as lost.
        out.append((doc["exchange"], doc["latency_ms"]))
    return out


def rows(study, batches, jobs_of, objects, identity):
    """The lines, in registered order. Jobs that are still open are left out and counted."""
    owner = {(slot["batch_id"], slot["slot"]): key for key, slot in study._slots.items()}
    open_jobs, seen = 0, set()
    for batch in batches:
        for job in sorted(jobs_of(batch), key=lambda j: j["slot"]):
            key = owner[batch, job["slot"]]
            sales._require(job["attempt"] == 1 and key not in seen, "a second attempt was made")
            seen.add(key)
            if job["status"] not in ("accepted", "failed"):
                open_jobs += 1
                continue
            expected = study._slots[key]
            sales._require(all(job[k] == expected[k] for k in ("batch_id", "slot", "scenario_id", "model",
                                                               "budget_microusd", "attempt")), "job differs from its slot")
            _, i = study._positions[key]
            found = saved(objects, job, len(study._cases[i]["turns"]))
            exchanges = [exchange for exchange, _ in found]
            # This rebuilds each request, and checks its signature, charge and the reply it was built from.
            study.next_body(key, wave=study._cases[i]["wave"], job=dict(job, **expected, reward_rate_bps=13000),
                            exchanges=exchanges, identity=identity)
            yield dict(assignment=key, status=job["status"], turns=[dict(
                request_sha256=e["request_sha256"], response=e["response"], cost_microusd=e["cost_microusd"],
                latency_ms=ms) for e, ms in found])
    if open_jobs:
        print(f"{open_jobs} jobs are still open and left out")


def opus_rows(study, study_name, jobs_of, objects, identity, *, pilot=False):
    """Private companion for separately approved Opus comparisons.

    A successful native worker stores its settled usage and monotonic duration in
    the content-addressed artifact. Its full journal is signature-checked by
    next_body. This is an archived usage snapshot, not a fresh per-call ledger
    read or a proof of the original reservation. Failed and open jobs remain
    unresolved. The caller must independently authenticate the native job list,
    vault identity, study pins and archive provenance before scoring.
    """
    batch, slots = _opus_ledger_scope(study, study_name, pilot)
    from lab_arena.collection_sales_studies import opus_caps
    caps = opus_caps(study_name)
    count = len(study._slots)
    jobs, seen_ids = {}, set()
    for job in jobs_of(batch):
        i = job["slot"]
        sales._require(type(i) is int and 0 <= i < count and i not in jobs
                       and type(job["job_id"]) is str and job["job_id"] and job["job_id"] not in seen_ids,
                       "duplicate or invalid Opus job")
        jobs[i] = job
        seen_ids.add(job["job_id"])

    for i, key, expected in slots:
        job = jobs.get(i)
        if job is None:
            yield dict(assignment=key, status="unresolved", reason="missing_job")
            continue
        fields = ("batch_id", "slot", "scenario_id", "model", "budget_microusd", "attempt",
                  "harness_commit", "mode")
        sales._require(all(type(job.get(k)) is type(expected[k]) and job[k] == expected[k] for k in fields)
                       and type(job.get("miner_hotkey")) is str and job["miner_hotkey"]
                       and type(job.get("price_microusd")) is int and job["price_microusd"] >= 0
                       and job.get("reward_rate_bps") in (None, 13000),
                       "Opus job differs from registered slot")
        public_job = {k: job[k] for k in (*fields, "job_id", "miner_hotkey", "status", "artifact_sha256",
                                        "price_microusd")}
        if "reward_rate_bps" in job:
            public_job["reward_rate_bps"] = job["reward_rate_bps"]
        if job["status"] != "accepted":
            yield dict(assignment=key, job=public_job, status="unresolved", reason="job_not_accepted")
            continue
        try:
            doc = read_artifact(objects, batch, job["job_id"], "sales-evaluation",
                                {"sha256": job["artifact_sha256"]}, LIMIT)
            events, times = doc["exchanges"], doc["latency_ms"]
            sales._require(doc["job_id"] == job["job_id"] and doc["slot"] == i
                           and type(events) is list and type(times) is list
                           and 1 <= len(events) == len(times) <= len(caps)
                           and sum(caps) == expected["budget_microusd"], "invalid Opus archive")
            total = doc["settled_microusd"]
            for n, (event, ms) in enumerate(zip(events, times)):
                sales._require(set(event) == {"id", "request_sha256", "response_sha256", "cost_microusd",
                                             "generation_id", "response", "vault_receipt"}
                               and type(ms) is int and ms >= 0 and event["id"] == f"eval-{n}"
                               and type(event["cost_microusd"]) is int and 0 < event["cost_microusd"] <= caps[n],
                               "Opus archive has an unpriced or unexpected exchange")
            sales._require(type(total) is int and total == sum(e["cost_microusd"] for e in events),
                           "Opus archive has no matching settled usage")
            if job.get("reward_rate_bps") is not None:
                sales._require(job["price_microusd"] == (total * job["reward_rate_bps"] + 9999) // 10000,
                               "Opus recorded price differs from settled cost")
            else:
                sales._require(job["price_microusd"] > 0, "missing Opus recorded price")
            # The native replay verifies the signature, request, response, job,
            # model and transcript against the pinned study. Its synthetic rate
            # here is the pinned 1.30x protocol rate, as in the standard export.
            tail = study.next_body(key, wave=1, job=dict(job, price_microusd=expected["price_microusd"],
                                                        reward_rate_bps=13000),
                                   exchanges=events, identity=identity)
            sales._require(tail is None, "unfinished Opus archive")
        except (KeyError, TypeError, ValueError, OSError, trust.TrustError):
            yield dict(assignment=key, job=public_job, status="unresolved", reason="archive_unconfirmed")
            continue
        proof = dict(event=events[0]) if len(caps) == 1 else dict(events=events)
        yield dict(assignment=key, job=public_job, status="archived", **proof,
                   archive=dict(artifact_sha256=job["artifact_sha256"], settled_microusd=total,
                                latency_ms=times[0] if len(caps) == 1 else times, request_count=len(events),
                                cost_source="native_sales_artifact_settled_usage",
                                timing_source="native_sales_worker_monotonic_ms"))


def main(argv=None):
    from lab_arena.service import S3ObjectStore
    from lab_arena.store import PostgrestTransport
    from scripts.lab_arena_restart_claim_guard import _read_scoped_environment

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("study", choices=sorted(sales.STUDIES))
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--environment-file", type=Path, required=True)
    output = parser.add_mutually_exclusive_group(required=True)
    output.add_argument("--out", type=Path)
    output.add_argument("--opus-accounting-out", type=Path,
                        help="write only the private signature and accounting export for approved Opus studies")
    parser.add_argument("--opus-pilot", action="store_true", help="limit companion to the two opening slots")
    a = parser.parse_args(argv)
    if a.opus_pilot and not a.opus_accounting_out:
        parser.error("--opus-pilot requires --opus-accounting-out")
    from lab_arena.collection_sales_studies import OPUS_COMPARISONS
    if bool(a.opus_accounting_out) != (a.study in OPUS_COMPARISONS):
        parser.error("only the dedicated accounting export may read an Opus comparison")
    study = sales.installed(a.inputs, a.study)
    if a.opus_accounting_out:
        _opus_ledger_scope(study, a.study, a.opus_pilot)
    env = _read_scoped_environment(a.environment_file)
    missing = [name for name in NEEDED if not env.get(name)]
    if missing:
        parser.error(f"the environment file does not set {', '.join(missing)}")
    deployment = trust.load_deployment()
    identity, _ = trust.connect(deployment)
    trust.on_chain(deployment, identity, trust.BASE_RPC)
    database = PostgrestTransport(env["LAB_ARENA_SUPABASE_URL"], service_key=env["LAB_ARENA_SERVICE_KEY"])
    objects = S3ObjectStore(env["LAB_ARENA_BUCKET"], prefix=env.get("LAB_ARENA_OBJECT_PREFIX", ""))
    def jobs_of(batch):
        return database.rpc("collection_batch_jobs_v1", {"p_batch": batch})

    if a.opus_accounting_out:
        lines = list(opus_rows(study, a.study, jobs_of, objects, identity, pilot=a.opus_pilot))
    else:
        lines = list(rows(study, sales.STUDIES[a.study]["batches"], jobs_of, objects, identity))
    path = a.opus_accounting_out or a.out
    with os.fdopen(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "w", encoding="utf-8") as out:
        out.writelines(json.dumps(line, sort_keys=True) + "\n" for line in lines)
    if a.opus_accounting_out:
        print(json.dumps(dict(opus_archive_status=dict(Counter(line["status"] for line in lines))), sort_keys=True))
        return
    print(json.dumps(dict(jobs=dict(Counter(line["status"] for line in lines)), registered=len(study._slots),
                          settled_microusd=sum(t["cost_microusd"] for line in lines for t in line["turns"]))))


if __name__ == "__main__":
    main()
