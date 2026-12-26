"""Save one matched study's delivered replies for Poet's importer. Reads the ledger and private store, changes nothing.

    python -m scripts.export_sales_study fresh-code-832 --inputs <experiment inputs>
                                         --environment-file <file> --out <new private file>

One JSON line for each finished job: its assignment, status and saved exchanges, with the exact provider response, its
settled charge and its time. Every exchange is checked against the vault's signature, the job and the request this
study registered. The file holds model replies: keep it private. Only counts are printed.

The database and store come from the environment file alone. The vault comes from the shipped deployment.json and is
proved over the network, through its own address and Base, before anything is read. Run this on the gateway host: a vault
boot whose TLS key is not pinned also needs the dstack verifier there.
"""
import argparse
from collections import Counter
import json
import os
from pathlib import Path

from lab_arena import collection_sales_workflows as sales
from lab_arena.collection_journal import WorkflowJournal
from lab_arena.collection_workflow import read_artifact
from lead_order_vault import trust

NEEDED = ("LAB_ARENA_SUPABASE_URL", "LAB_ARENA_SERVICE_KEY", "LAB_ARENA_BUCKET")
LIMIT = 16 << 20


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


def main(argv=None):
    from lab_arena.service import S3ObjectStore
    from lab_arena.store import PostgrestTransport
    from scripts.lab_arena_restart_claim_guard import _read_scoped_environment

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("study", choices=sorted(sales.STUDIES))
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--environment-file", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    a = parser.parse_args(argv)
    study, env = sales.installed(a.inputs, a.study), _read_scoped_environment(a.environment_file)
    missing = [name for name in NEEDED if not env.get(name)]
    if missing:
        parser.error(f"the environment file does not set {', '.join(missing)}")
    deployment = trust.load_deployment()
    identity, _ = trust.connect(deployment)
    trust.on_chain(deployment, identity, trust.BASE_RPC)
    database = PostgrestTransport(env["LAB_ARENA_SUPABASE_URL"], service_key=env["LAB_ARENA_SERVICE_KEY"])
    objects = S3ObjectStore(env["LAB_ARENA_BUCKET"], prefix=env.get("LAB_ARENA_OBJECT_PREFIX", ""))
    lines = list(rows(study, sales.STUDIES[a.study]["batches"],
                      lambda batch: database.rpc("collection_batch_jobs_v1", {"p_batch": batch}), objects, identity))
    with os.fdopen(os.open(a.out, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "w", encoding="utf-8") as out:
        out.writelines(json.dumps(line, sort_keys=True) + "\n" for line in lines)
    print(json.dumps(dict(jobs=dict(Counter(line["status"] for line in lines)), registered=len(study._slots),
                          settled_microusd=sum(t["cost_microusd"] for line in lines for t in line["turns"]))))


if __name__ == "__main__":
    main()
