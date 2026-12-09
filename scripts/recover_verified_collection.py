"""Replay finished standing work. Apply only verified original receipts to a current open epoch."""

import argparse
from contextlib import closing
from dataclasses import asdict
import json
from pathlib import Path
from uuid import UUID

from lab_arena.collection_experiment import (
    CAPTURE_V2,
    SCHEMA,
    experiment_metadata,
    load_experiment,
    source_revisions,
)
from lab_arena.collection_judge import claim_verdict
from lab_arena.collection_quality import verify_split
from lab_arena.collection_pool import (
    POOL_PAYMENT_RULE,
    POOL_SCOPE,
    pool_target_microusd,
)
from lab_arena.collection_trajectories import verified_grants
from lab_arena.collection_worker import native_payment_evidence
from lab_arena.collection_workflow import read_artifact, store_artifact
from lab_arena.service import S3ObjectStore
from scripts.arena_rds_migration import connect
from scripts.gateway_iam_session import AWS_CLIENT_CONFIG, gateway_iam_session


class FundingConsent:
    def __init__(self, database):
        self.database = database

    def rpc(self, function, params):
        if function != "collection_training_consents_v1":
            raise ValueError("unexpected consent query")
        with self.database.cursor() as cur:
            cur.execute(
                "SELECT public.collection_training_consents_v1(%s)",
                (params["p_batch"],),
            )
            return cur.fetchone()[0]


def replay(db, objects, job_id, prompt):
    with db.cursor() as cur:
        cur.execute(
            """SELECT batch_id,miner_hotkey,model,scenario_id,harness_commit,reward_rate_bps,
                       artifact_sha256,price_microusd,slot FROM public.collection_jobs
                       WHERE job_id=%s AND network='finney' AND netuid=71 AND mode='live' AND status='failed' AND accepted_epoch IS NULL""",
            (job_id,),
        )
        data = cur.fetchone()
    if not data:
        raise ValueError("original job is not a failed, unpaid assignment")
    batch, hotkey, model, scenario, agent, rate, source, price, slot = data
    if not source or price or not batch.startswith("pool-"):
        raise ValueError("original job lacks a finished standing artifact")
    job = dict(
        job_id=job_id,
        batch_id=batch,
        miner_hotkey=hotkey,
        model=model,
        scenario_id=scenario,
        harness_commit=agent,
        mode="live",
        **({"reward_rate_bps": rate} if rate is not None else {}),
    )
    ref = json.loads(
        objects.get_bounded(f"collection/{batch}/{job_id}/interruption.json", 8192)
    )
    if ref["sha256"] != source:
        raise ValueError("interruption pointer differs from terminal job")
    failure = read_artifact(objects, batch, job_id, "interruption", ref, 8 << 20)
    if (
        failure["job_id"] != job_id
        or failure.get("generator_finished") is not True
        or failure.get("cause") not in (
            "ArenaStoreError", "ArenaStoreUnavailable", "ArenaChainError",
            # The chain reader's shared cooldown, an ArenaChainError subclass.
            "ChainHandshakeThrottled",
        )
    ):
        raise ValueError(
            "source is not a finished generator interrupted by an infrastructure failure"
        )
    archive = failure["archived"]
    raw = read_artifact(
        objects, batch, job_id, "settings", archive["settings"], 2 << 20
    )
    spec = load_experiment(raw, prompt, for_archive=True)
    if spec.batch_id != batch or raw.get("payment_rule") != POOL_PAYMENT_RULE or not 0 <= slot < len(spec.slots):
        raise ValueError("incorrect original standing assignment")
    case, arm, repeat = spec.slots[slot]
    expected_meta = experiment_metadata(spec, case, arm, repeat)
    if (failure["experiment"] != expected_meta or case["scenario_id"] != scenario
            or arm["model"] != model or source_revisions(raw)[0] != agent):
        raise ValueError("interruption does not match its frozen slot")
    grant = verified_grants(
        FundingConsent(db),
        batch,
        [job],
        mode="live",
        scope=POOL_SCOPE,
        digest=raw["terms_sha256"],
        subset=True,
    )[job_id]
    packet = read_artifact(
        objects, batch, job_id, "judge-input", archive["judge-input"], 8 << 20
    )
    stamp = read_artifact(objects, batch, job_id, "split-stamp", archive["split-stamp"], 2 << 20)
    split = read_artifact(objects, batch, job_id, "split", archive["split"], 128 << 20)
    verify_split(stamp, split)
    if stamp != packet.get("split"):
        raise ValueError("original split stamp differs from the verified judge input")
    manifest = dict(
        schema=SCHEMA,
        job_id=job_id,
        batch_id=batch,
        model=model,
        scenario_id=scenario,
        harness_commit=agent,
        builder_commit=source_revisions(raw)[1],
        experiment=failure["experiment"],
        generator=archive["generator"],
        packet=archive["judge-input"],
        split=archive["split"],
        split_stamp=stamp,
        settings=archive["settings"],
        calls=archive["generation-receipts"],
        claim_verdict=claim_verdict(packet),
        events=failure["events"],
        claim_votes=[],
        payment_rule=POOL_PAYMENT_RULE,
        capture_version=CAPTURE_V2,
        judge_policy=asdict(spec.policy),
    )
    for field, kind, expected in (
        ("student_source", "student-source", case.get("source_sha256")),
        ("producer_attestation", "producer-attestation", raw.get("provenance_sha256") if case.get("source_sha256") else None),
    ):
        ref = archive.get(kind)
        if (ref or {}).get("sha256") != expected:
            raise ValueError("correction provenance differs from its frozen source")
        if ref is not None:
            read_artifact(objects, batch, job_id, kind, ref, 128 << 20)
            manifest[field] = ref
    if arm["role"] == "continuation" and scenario.startswith("P8-"):
        manifest["uses_checkpoint_evidence"] = True
    receipts = []
    proof = native_payment_evidence(objects, job, manifest, receipts_out=receipts)
    if "native-verification" in archive:
        recorded = read_artifact(objects, batch, job_id, "native-verification", archive["native-verification"], 4 << 20)
        if recorded != proof:
            raise ValueError("replayed verification differs from its original")
    if "manifest" in archive:
        original_manifest = read_artifact(objects, batch, job_id, "manifest", archive["manifest"], 2 << 20)
        if original_manifest != {**manifest, "verification": archive.get("native-verification")}:
            raise ValueError("replayed manifest differs from its original")
    if proof["complete_verified"] is not True or not receipts:
        raise ValueError("native replay did not verify a complete trajectory")
    with db.cursor() as cur:
        cur.execute(
            """SELECT c.request_id,c.request_hash,r.response_hash,r.provider_id,r.cost_microusd,r.http_status
            FROM public.collection_calls c LEFT JOIN public.collection_call_receipts r USING(job_id,request_id)
            JOIN public.collection_jobs j USING (job_id)
            WHERE c.job_id=%s AND c.provider='openrouter' AND c.key_id=j.openrouter_key_id""",
            (job_id,),
        )
        original = {r[0]: tuple(r[1:]) for r in cur.fetchall()}
        cur.execute("SELECT public.collection_pool_target_v1(%s)", (job_id,))
        target = cur.fetchone()[0]
    if (
        len(receipts) != len(original)
        or len(receipts) != grant["generator_calls"]
        or grant["miner_cost_microusd"] != proof["cost_microusd"]
        or target != pool_target_microusd(job, proof["cost_microusd"])
    ):
        raise ValueError(
            "original bill or signed entitlement differs from native replay"
        )
    for i, (generation, cost, pointer_hash) in enumerate(receipts, 1):
        request = f"generate-{i}"
        sent = read_artifact(
            objects,
            batch,
            job_id,
            f"provider-{i:04d}",
            {"sha256": pointer_hash},
            128 << 20,
        )
        wire = read_artifact(
            objects, batch, job_id, "wire-" + request, sent["response_ref"], 128 << 20
        )
        # The broker adds the frozen routing controls to the agent's original
        # request. The reservation and the wire receipt hash those sent bytes.
        if original.get(request) != (
            wire["request_sha256"], wire["response_sha256"], generation, cost, 200
        ):
            raise ValueError(
                "provider generation, bill or wire hashes differ from ledger"
            )
    return job, source, manifest, proof, target


def recover(db, objects, job_id, prompt, apply):
    with db.cursor() as cur:
        cur.execute(
            "SELECT to_regclass('public.collection_verified_finalizations') IS NOT NULL"
        )
        if cur.fetchone()[0]:
            cur.execute(
                """SELECT a.target_microusd,a.source_epoch,j.price_microusd,j.accepted_epoch,j.artifact_sha256=a.manifest_sha256
                FROM public.collection_verified_finalizations a JOIN public.collection_jobs j USING(job_id)
                WHERE a.job_id=%s AND j.status='accepted'""",
                (job_id,),
            )
            existing = cur.fetchone()
            if existing:
                amount, epoch, price, accepted, same_hash = existing
                if (amount, epoch) != (price, accepted) or not same_hash:
                    raise ValueError("existing finalization differs from earning")
                return dict(
                    job=job_id,
                    status="already accepted",
                    target_microusd=amount,
                    quote_epoch=epoch + 1,
                )
    job, source, manifest, proof, target = replay(db, objects, job_id, prompt)
    result = dict(
        job=job_id,
        miner_hotkey=job["miner_hotkey"],
        target_microusd=target,
        verified_calls=proof["calls"],
        cost_microusd=proof["cost_microusd"],
        task_pass=proof["task_pass"],
    )
    if not apply:
        return dict(result, status="verified")
    batch = job["batch_id"]
    manifest["verification"] = store_artifact(
        objects, batch, job_id, "native-verification", proof
    )
    canonical = store_artifact(objects, batch, job_id, "manifest", manifest)
    label = "accepted" if proof["task_pass"] else "code_rejected"
    with db, db.cursor() as cur:
        cur.execute(
            """INSERT INTO public.collection_verified_finalizations(job_id,interruption_sha256,
                    manifest_sha256,training_status,source_epoch,target_microusd)
                    SELECT %s,%s,%s,%s,max(epoch),%s FROM public.collection_epoch_capacity
                    ON CONFLICT(job_id) DO NOTHING""",
            (job_id, source, canonical["sha256"], label, target),
        )
        cur.execute(
            """SELECT j.status,j.price_microusd,j.accepted_epoch,j.artifact_sha256
                       FROM public.collection_jobs j WHERE j.job_id=%s""",
            (job_id,),
        )
        status, price, epoch, sha = cur.fetchone()
        if status != "accepted" or price != target or sha != canonical["sha256"]:
            raise ValueError("settlement readback differs from verified source")
    return dict(result, status=status, quote_epoch=epoch + 1, manifest_sha256=sha)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job", type=UUID, action="append", required=True)
    parser.add_argument("--prompt", type=Path, required=True)
    parser.add_argument("--local-port", type=int, required=True)
    parser.add_argument("--ca-file", type=Path, required=True)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    prompt = json.loads(args.prompt.read_bytes())
    session = gateway_iam_session(profile="leadpoet-lab")
    objects = S3ObjectStore(
        "leadpoet-attested-v2-artifacts-493765492819",
        client=session.client("s3", config=AWS_CLIENT_CONFIG),
    )
    with closing(connect(args.local_port, args.ca_file)) as db:
        with db.cursor() as cur:
            cur.execute("SET ROLE lab_arena_owner")
        for job in args.job:
            print(
                json.dumps(recover(db, objects, str(job), prompt, args.apply)),
                flush=True,
            )


if __name__ == "__main__":
    main()
