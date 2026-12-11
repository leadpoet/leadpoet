"""One licensed train-split research assignment, executed by the existing private relay."""

from __future__ import annotations

from contextlib import ExitStack
from functools import partial
from pathlib import Path
import json
import os
import re
import tempfile
import time
from uuid import UUID
from zipfile import ZIP_DEFLATED, ZipFile

from lab_arena import collection_judge as judge, collection_logging, contracts, store
from lab_arena.collection_broker import CollectionBroker
from lab_arena.collection_experiment import Experiment, finish_pool_job
from lab_arena.collection_intake import GENERATOR_ROUTES, RESEARCH_SCENARIO, MAX_MICROUSD
from lead_order_vault.standing_credit import PLAIN_HTML_TARIFF
from lab_arena.collection_research_capture import INDEPENDENT_PAYERS
from lab_arena.collection_research_grading import GRADER, exportable_grade
from lab_arena.collection_pool import (
    LIVE_RESEARCH_POOL_SCOPE,
    RESEARCH_BATCH_RATE,
    POOL_PAYMENT_RULE,
    pool_target_microusd,
)
from lab_arena.collection_prices import claim_at_current_price
from lab_arena.collection_trajectories import verified_grants
from lab_arena.collection_workflow import CHAMPION_REV, PUBLIC_COMPANY_AGENT_REV, POET_REV, read_artifact, store_artifact


SCHEMA = "collection.licensed-research-pool.v1"
# Read-only roster of finished, labelled live research jobs (migration 932).
store.FUNCTION_SIGNATURES.setdefault("collection_research_export_jobs_v1", (("p_terms", "text[]"),))
store.FUNCTION_SIGNATURES.setdefault("collection_research_room_v1", (("p_epoch", "bigint"),))
LEGACY_GRADER = "native_frozen_company_labels_v1"


def research_agent_revision(raw, *, historical=False):
    """The agent revision a pack runs. A new run needs today's pinned agent; a historical pack
    (export only) keeps the revision it was frozen with, which its batch id and the job's
    database row both record."""
    if "agent_revision" not in raw:
        return CHAMPION_REV
    revision = raw["agent_revision"]
    if ((revision != PUBLIC_COMPANY_AGENT_REV if not historical
         else not (isinstance(revision, str) and re.fullmatch(r"[0-9a-f]{40}", revision)))
            or raw.get("payer_selection") != INDEPENDENT_PAYERS
            or raw.get("required_research_tariff") != PLAIN_HTML_TARIFF):
        raise ValueError("unapproved research agent or funding scope")
    return revision


def load_research_pack(raw, prompt, *, historical=False):
    fields = {
        "schema",
        "mode",
        "task_scope",
        "terms_sha256",
        "payment_rule",
        "registration_id",
        "model",
        "scenario_id",
        "budget_microusd",
        "research_index_sha256",
        "seed",
    }
    if (
        set(raw) - {"payer_selection","required_research_tariff","agent_revision"} != fields
        or ("required_research_tariff" in raw and (raw.get("payer_selection") != INDEPENDENT_PAYERS
                                                  or raw["required_research_tariff"] != PLAIN_HTML_TARIFF))
        or raw["schema"] != SCHEMA
        or raw["mode"] != "live"
        or raw["task_scope"] != LIVE_RESEARCH_POOL_SCOPE
        or raw["terms_sha256"] not in RESEARCH_BATCH_RATE
        or raw["payment_rule"] != POOL_PAYMENT_RULE
        or raw["model"] not in GENERATOR_ROUTES
        or not RESEARCH_SCENARIO.fullmatch(raw["scenario_id"])
        or len(raw["scenario_id"]) > 99
        or ("payer_selection" in raw and (raw["payer_selection"] != INDEPENDENT_PAYERS or raw["registration_id"] is not None))
        or ("payer_selection" not in raw and str(UUID(raw["registration_id"])) != raw["registration_id"])
        or type(raw["budget_microusd"]) is not int
        or not 1 <= raw["budget_microusd"] <= MAX_MICROUSD
        or not re.fullmatch(r"[a-f0-9]{64}", raw["research_index_sha256"])
    ):
        raise ValueError("invalid standing research pack")
    # The pinned case's frozen Arena scorer grades the actual returned companies fresh.
    # Its judge calls are platform funded; no miner-funded panel or judge charge exists.
    routes = {model: route.tag for model, route in GENERATOR_ROUTES.items()}
    routes.update({model: entry.route for model, entry in judge.QUALIFICATION_JUDGES.items()})
    settings = contracts.document_hash(
        [raw, research_agent_revision(raw, historical=historical), POET_REV, GENERATOR_ROUTES[raw["model"]], judge.digest(prompt)]
    )
    batch = "pool-" + settings.removeprefix("sha256:")
    policy = judge.BatchPolicy(batch, raw["seed"], judge.digest(prompt))
    slots = (
        (
            {"scenario_id": raw["scenario_id"]},
            {"model": raw["model"], "budget_microusd": raw["budget_microusd"]},
            0,
        ),
    )
    return Experiment(raw, settings, batch, routes, slots, policy)


def training_status(checks):
    # A retrieval-only fallback can supply useful evidence but cannot prove the
    # native qualification class. Keep such records private pending a real grade.
    required = (
        "answered",
        "shape",
        "privacy",
        "training_split",
        "complete_authorized_research_capture",
        "native_coverage",
    )
    if not all(checks.get(k) is True for k in required):
        return None
    native = ("distinct_companies", "nonempty_output", "native_qualified")
    if not all(type(checks.get(k)) is bool for k in native):
        return None
    return "accepted" if all(checks[k] for k in native) else "code_rejected"


CLAIM_RETRY_SECONDS = 4
PRICE_MAX_AGE_SECONDS = 600
# With standing claims slowed on Dec 11 (18:14-18:20Z), finishing standing jobs freed about 5,400
# microusd of epoch room a second, so one hold frees a $0.20 job's room in under a minute.
HOLD_SECONDS = 120
HOLD_GAP_SECONDS = 60  # Standing lanes claim freely between holds.
MAX_HOLDS = 2  # A second hold covers an epoch change. After that, holding only pauses standing work.


def research_room(database, epoch):
    """The epoch room the research claim compares its budget with, or None if not current."""
    return database.rpc("collection_research_room_v1", {"p_epoch": epoch})


def claim_research_job(intake, spec, prices, *, wait_seconds=0, refresh=None, hold=None, room=None,
                       clock=time.monotonic, sleep=time.sleep):
    """Claim the pack's one slot, retrying for up to wait_seconds while epoch room is short.

    A research job needs one gap of its budget in the epoch room (after the 1.30 rate). Standing
    lanes keep that room near zero while they have work (Dec 11, 18:05-18:14Z: every reading
    under 128,000 microusd, median about 20,000), so retrying alone rarely finds it. When `room()`
    reports less than the budget, `hold` (every standing claim-admission queue) pauses new standing
    claims for at most HOLD_SECONDS while running jobs finish, at most MAX_HOLDS times per job,
    HOLD_GAP_SECONDS apart, and is released as soon as the claim lands. A refusal for any other
    reason, an unknown room, or a hold that cannot be taken just waits unheld. Each attempt
    previews and claims back to back at a price already read, so the room it sees free is the
    room it takes. Running jobs, prices, payers, signed limits and the epoch limit are unchanged;
    standing claims only start later."""
    model = spec.raw["model"]
    need = spec.raw["budget_microusd"]
    claim = partial(intake.claim_research_pool, spec, research_agent_revision(spec.raw))
    deadline = clock() + wait_seconds
    table = priced = None

    def attempt():
        nonlocal table, priced
        if table is None or clock() - priced >= PRICE_MAX_AGE_SECONDS:
            table, priced = prices(model), clock()
        # The usual preview, then the claim, with the price already read: no provider
        # catalog request sits between seeing the room and taking it.
        return claim_at_current_price(claim, lambda m, t=table: t if m == model else prices(m))

    def room_is_short():
        if room is None:
            return True
        try:
            free = room()
        except Exception:
            return False
        return type(free) is int and free < need

    job, pricing = attempt()
    holds, held_until, next_hold = 0, None, clock()
    with ExitStack() as held:
        while job is None and clock() + CLAIM_RETRY_SECONDS <= deadline:
            if (hold is not None and held_until is None and holds < MAX_HOLDS and clock() >= next_hold
                    and room_is_short()):
                holds += 1
                try:
                    held.enter_context(hold())
                    held_until = clock() + HOLD_SECONDS
                except OSError:  # Busy (TimeoutError), missing or unreadable: wait unheld.
                    next_hold = clock() + HOLD_GAP_SECONDS
            sleep(CLAIM_RETRY_SECONDS)
            if refresh is not None:
                refresh()
            job, pricing = attempt()
            if held_until is not None and (job is not None or clock() + CLAIM_RETRY_SECONDS > held_until):
                held.close()
                held_until, next_hold = None, clock() + HOLD_GAP_SECONDS
    return job, pricing


def run_research_pack(spec, research, intake, database, objects, transport, prices, owner_lookup, epoch,
                      *, wait_seconds=0, refresh=None, hold=None, room=None):
    license_doc = research.grant.document
    research.grant.active()
    for field, expected in (
        ("batch_id", spec.batch_id),
        ("registration_id", spec.raw["registration_id"]),
        ("scenario_id", spec.raw["scenario_id"]),
        ("model", spec.raw["model"]),
        ("terms_sha256", spec.raw["terms_sha256"]),
    ):
        if license_doc[field] != expected:
            raise ValueError("deployed research license differs from frozen pack")
    public_tariff = spec.raw.get("required_research_tariff")
    if bool(research.grant.public_company) != (public_tariff == PLAIN_HTML_TARIFF):
        raise ValueError("public corporate source policy differs from the licensed pack")
    if license_doc.get("payer_selection") != spec.raw.get("payer_selection"):
        raise ValueError("licensed payer selection differs from frozen pack")
    independent = "payer_selection" in spec.raw
    if not independent and owner_lookup(license_doc["miner_hotkey"]).coldkey != license_doc["owner_coldkey"]:
        raise ValueError("research funding owner changed")
    job, pricing = claim_research_job(intake, spec, prices, wait_seconds=wait_seconds, refresh=refresh,
                                      hold=hold, room=room)
    if job is None:
        return 0
    rid, batch = job["job_id"], job["batch_id"]
    artifact = None
    try:
        if (
            (not independent and any(job.get(k) != license_doc[k]
             for k in ("registration_id", "miner_hotkey", "owner_coldkey")))
            or job.get("model") != spec.raw["model"]
            or job.get("scenario_id") != spec.raw["scenario_id"]
            or job.get("mode") != "live"
            or job.get("reward_rate_bps") != RESEARCH_BATCH_RATE[spec.raw["terms_sha256"]]
            or not job.get("deepline_key_id")
        ):
            raise ValueError("licensed registration differs from governed assignment")
        authorization = verified_grants(
            database,
            batch,
            [job],
            mode="live",
            scope=LIVE_RESEARCH_POOL_SCOPE,
            digest=spec.raw["terms_sha256"],
            subset=True,
        )
        tool_funder = authorization[rid].get("deepline_funder")
        if bool(tool_funder) != independent:
            raise ValueError("actual provider funding differs from the licensed case")
        if independent:
            if (tool_funder["consent"]["body"].get("source_profile") == "public-company-html-v1") != bool(public_tariff):
                raise ValueError("signed Deepline data handling differs from the case grant")
            for payer in (job, tool_funder):
                if owner_lookup(payer["miner_hotkey"]).coldkey != payer["owner_coldkey"]:
                    raise ValueError("research payer owner changed")
            job = {**job, "deepline_funder": {k: tool_funder[k] for k in ("registration_id", "miner_hotkey", "owner_coldkey")}}
        if public_tariff:
            job = {**job, "required_research_tariff": public_tariff, "task_scope": LIVE_RESEARCH_POOL_SCOPE}
        row, packet = research(
            dict(job, task_scope=LIVE_RESEARCH_POOL_SCOPE, terms_sha256=spec.raw["terms_sha256"]),
            CollectionBroker(intake, database, transport, dict(job, task_scope=LIVE_RESEARCH_POOL_SCOPE), pricing, routes=spec.routes),
        )
        if (
            row["run"] != rid
            or packet["run_id"] != rid
            or row["teacher"] != job["model"]
            or packet["scenario_id"] != job["scenario_id"]
            or row["research_evidence"]["grant_sha256"] != research.grant.sha256
        ):
            raise ValueError("research evidence differs from governed assignment")
        save = partial(store_artifact, objects, batch, rid)
        label = training_status(packet["checks"])
        native_grade = row.pop("native_grade", None)
        manifest = {
            "training_status": label,
            "job_id": rid,
            "batch_id": batch,
            "settings_sha256": spec.settings_hash,
            "license": save("license", license_doc),
            "generator": save("generator", row),
            "packet": save("judge-input", packet),
            "grader": GRADER,
            # Lease, scorer output, company classes and the platform grader
            # ledger. The grader's spend is never part of the miner's cost.
            **({"native_grade": native_grade} if native_grade is not None else {}),
        }
        artifact = save("manifest", manifest)["sha256"]
        status = "accepted" if label is not None else "failed"
        quality = (
            {"payment_rule": POOL_PAYMENT_RULE, "training_status": label}
            if label is not None
            else {"training_status": "incomplete", "completion_reason": "research_evidence_unverified"}
        )
    except Exception:
        finish_pool_job(intake, database, job, "failed", {}, artifact, epoch)
        raise
    # Never convert a lost settlement acknowledgement into a different outcome.
    try:
        finish_pool_job(intake, database, job, status, quality, artifact, epoch)
    except (collection_logging.PromptStored, collection_logging.PromptCheckUnavailable):
        # Refused before anything was sent: close the run now, not at lease expiry.
        finish_pool_job(intake, database, job, "failed", {}, artifact, epoch)
        raise
    return 1


def export_research_pack(spec, database, objects, output):
    """Export a pack's job; the pack file must also match the job's frozen record."""
    return export_research_job(spec.batch_id, database, objects, output, pack=spec.raw)


def export_research_job(batch, database, objects, output, *, pack=None):
    """Export one finished research job from its own frozen record, never from today's pins.

    The trust anchor is the job's database row. The governed claim froze the agent revision
    (harness_commit, then the gateway's approved pin) and the run's manifest hash, and neither
    can change afterwards. The manifest is read by that hash; the license is chained to the
    captured evidence by its hash; price, rate and funding are checked against the miners'
    signed grants. So an agent pin bump never strands an earlier job, and no list of past
    revisions has to be kept. With a pack file, the pack must also match all of these."""
    jobs = database.rpc("collection_batch_jobs_v1", {"p_batch": batch})
    if len(jobs) != 1:
        raise ValueError("expected one frozen licensed research job")
    job = jobs[0]
    rid = job["job_id"]
    if (
        job.get("status") != "accepted"
        or job["batch_id"] != batch
        or job["mode"] != "live"
        or not re.fullmatch(r"[0-9a-f]{40}", str(job.get("harness_commit")))
        or (pack is not None and (
            job["model"] != pack["model"]
            or job["scenario_id"] != pack["scenario_id"]
            or job["harness_commit"] != research_agent_revision(pack, historical=True)
            or job.get("reward_rate_bps") != RESEARCH_BATCH_RATE.get(pack["terms_sha256"])))
    ):
        raise ValueError("research job is incomplete or differs from the frozen pack")
    load = partial(read_artifact, objects, batch, rid)
    manifest = load("manifest", {"sha256": job["artifact_sha256"]}, 2 << 20)
    license_doc = load("license", manifest["license"], 128 << 10)
    terms = license_doc.get("terms_sha256")
    independent = "payer_selection" in license_doc
    if (
        manifest["job_id"] != rid
        or manifest["batch_id"] != batch
        or "pool-" + str(manifest["settings_sha256"]).removeprefix("sha256:") != batch
        or manifest["grader"] not in (GRADER, LEGACY_GRADER)
        or license_doc["batch_id"] != batch
        or terms not in RESEARCH_BATCH_RATE
        or job.get("reward_rate_bps") != RESEARCH_BATCH_RATE[terms]
        or license_doc["model"] != job["model"]
        or license_doc["scenario_id"] != job["scenario_id"]
        or (independent and license_doc["payer_selection"] != INDEPENDENT_PAYERS)
        or (pack is not None and (
            terms != pack["terms_sha256"]
            or license_doc.get("payer_selection") != pack.get("payer_selection")
            or (not independent and license_doc["registration_id"] != pack["registration_id"])))
    ):
        raise ValueError("research manifest differs from funded outcome")
    auth = verified_grants(
        database,
        batch,
        jobs,
        mode="live",
        scope=LIVE_RESEARCH_POOL_SCOPE,
        digest=terms,
    )[rid]
    if bool(auth.get("deepline_funder")) != independent:
        raise ValueError("signed Deepline grant differs from the frozen pack")
    if (
        (not independent and auth["registration_id"] != license_doc["registration_id"])
        or job["price_microusd"] != pool_target_microusd(job, auth["miner_cost_microusd"])
    ):
        raise ValueError("research manifest differs from funded outcome")
    row = load("generator", manifest["generator"], 128 << 20)
    packet = load("judge-input", manifest["packet"], 16 << 20)
    evidence = row["research_evidence"]
    label = training_status(packet["checks"])
    if (
        row["run"] != rid
        or packet["run_id"] != rid
        or row["teacher"] != job["model"]
        or packet["scenario_id"] != job["scenario_id"]
        or not label
        or label != manifest["training_status"]
        or evidence["complete"] is not True
        or contracts.document_hash(license_doc) != evidence["grant_sha256"]
    ):
        raise ValueError("research label or original license changed")
    # Preserve all eligible decisions and their distinct contexts. Native failures
    # remain explicitly negative; they never appear in the positive training file.
    segments = row["research_rows"]
    if not segments or any(
        seg.get("teacher") != job["model"] or seg.get("run") != rid or seg.get("task") != job["scenario_id"]
        for seg in segments
    ):
        raise ValueError("incomplete research decisions")
    metadata = {
        "batch_id": batch,
        "run_id": rid,
        "rows": len(segments),
        "training_status": label,
        "source_manifest_sha256": job["artifact_sha256"],
        "settings_sha256": manifest["settings_sha256"],
        "terms_sha256": terms,
        "agent_revision": job["harness_commit"],
        "grant_sha256": evidence["grant_sha256"],
        "cost_microusd": auth["miner_cost_microusd"],
        "price_microusd": job["price_microusd"],
    }
    if independent:
        tool = auth["deepline_funder"]
        tool_cost = tool["settled_microusd"]
        if type(tool_cost) is not int or not 0 <= tool_cost <= auth["miner_cost_microusd"]:
            raise ValueError("settled provider evidence differs from research total")
        metadata["funding"] = {
            provider: {"registration_id": original["registration_id"],
                       "consent_sha256": contracts.document_hash(original["consent"]), "settled_microusd": amount}
            for provider,original,amount in (("openrouter", auth, auth["miner_cost_microusd"]-tool_cost),
                                             ("deepline", tool, tool_cost))
        }
    if output.exists():
        raise FileExistsError(output)
    with tempfile.TemporaryDirectory(dir=output.parent) as td:
        stage = Path(td) / "research.zip"
        with ZipFile(stage, "x", compression=ZIP_DEFLATED) as z:
            z.writestr("metadata.json", contracts.canonical_json(metadata))
            z.writestr(
                "positive.jsonl" if label == "accepted" else "negative.jsonl",
                "".join(
                    contracts.canonical_json({
                        **segment, "scenario_id": job["scenario_id"], "run_id": rid,
                        "source_manifest_sha256": job["artifact_sha256"],
                    }) + "\n"
                    for segment in segments
                ),
            )
            for idx, digest in enumerate(evidence["event_hashes"]):
                key = f"collection/{batch}/{rid}/research-events/{idx:05d}.json"
                data = objects.get_bounded(key, 128 << 20)
                if contracts.hash_bytes(data) != digest:
                    raise ValueError("research event differs from frozen manifest")
                event = json.loads(data)
                if (event["batch_id"], event["job_id"], event["index"], event["grant_sha256"]) != (
                    batch,
                    rid,
                    idx,
                    evidence["grant_sha256"],
                ):
                    raise ValueError("research journal order or identity changed")
                # The complete journal contains private sources. Raw events remain
                # in their rights-scoped store; only original hashes leave this gate.
            z.writestr("provenance.json", contracts.canonical_json(evidence))
            grade = {}
            for name, link in sorted((manifest.get("native_grade") or {}).items()):
                if not isinstance(link, dict) or not re.fullmatch(r"[a-z]{1,16}", name):
                    raise ValueError("invalid native grade artifact reference")
                grade[name] = load("research-grade-" + name, link, 128 << 20)
            # Full grade artifacts stay in the private store; export the filtered copy.
            for name, value in exportable_grade(grade).items():
                z.writestr(f"native-grade/{name}.json", contracts.canonical_json(value))
        os.chmod(stage, 0o600)
        os.link(stage, output)
    return metadata
