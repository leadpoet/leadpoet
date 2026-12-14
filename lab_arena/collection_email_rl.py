"""SN71 evaluation-only email RL draft rosters (Poet-26B docs/email-rl-plan-2026-12-09.md).

Poet-26B's ``node/email_rl_briefs.py`` writes two private blocks of synthetic
cold-email briefs: ``anchors`` (600 briefs for untuned Inkling-2-Mini and three
open anchors) and ``closed_eval`` (200 validation and test briefs for GPT-6 Luna
and GPT-6.2 Sol). Each model cell is its own roster, so each cell has its own two
canary slots: slot 0 is the brief Poet chose as that cell's canary and slot 1 is
the next brief in Poet's order.

The prompts stay out of Git. This module pins the block digests and the exact
SHA-256 of every frozen request (``email_rl_requests.json``). The worker reads
the prompts from its private ``experiment-inputs/email-rl/<requests_sha256>/``
directory, and the gateway authorizes a request only when its hash is the frozen
hash of that model's cell.
"""

from __future__ import annotations

from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
from time import monotonic_ns
from typing import Any, Dict, List, Mapping, Optional, Tuple

from lab_arena import collection_judge as judge, ranked_campaign
from lab_arena.collection_gtm_workflows import digest
from lab_arena.collection_pool import POOL_PAYMENT_RULE, POOL_TERMS_HASH

# Poet-26B main after PR 131 (node/email_rl_briefs.py block export).
SOURCE = "36e6e911e62a3c00d07ad411f32ea8cbd111b7d1"
SCHEMA = "collection.email-rl-eval.v1"
ARTIFACT_KIND = "email-rl-draft"
GENERATOR_REVISION = "email-rl-briefs-v1"
SEED = 0
SPLIT_SIZES = (("train", 400), ("val", 50), ("test", 150))
CAP_MICROUSD = 50_000
# Poet's block asks for 800 output tokens. Arms at provider-default reasoning spend
# part of max_tokens on reasoning, so they keep the reviewed GTM ceiling for their
# route instead, as on the GTM rosters that settled on the same routes. On the
# 2026-12-10 canaries Kimi and Mistral spent 99% of those ceilings reasoning and
# stopped on length, so their *_off cells (migration 923) draft with reasoning off
# at 800 tokens, as Mini does. Mistral-Large-4 rejects reasoning off (Mistral error
# 3051: effort must be low, medium or high), so its mistral_low cell (migration 928)
# reasons at low effort. The vault admits reasoning that is on only above a
# 1,024-token ceiling; on Dec 11 probes low effort spent 258-923 reasoning tokens.
MAX_OUTPUT_TOKENS = 800
LOW_REASONING_MAX_TOKENS = 2048
FROZEN_PATH = Path(__file__).with_name("email_rl_requests.json")
INPUTS_SUBDIR = "email-rl"

BLOCKS: Dict[str, Dict[str, Any]] = {
    "anchors": {
        "splits": ("train", "val", "test"),
        "requests_sha256": "76de2e5801adb4dcc55304868375f00d77821f0f716b4ddf3d7f3e4c91c61ca7",
        "review_sha256": "e4e3b354aad34192d7ed4e32ff970fcb4e9f9b4faf730e96f2f948a623a8786b",
    },
    "closed_eval": {
        "splits": ("val", "test"),
        "requests_sha256": "fff4ef79a6567866b56f281067ec9e359c3c97be285ea0163a2be8ec19c30840",
        "review_sha256": "6aab083c6bed9eba1594458d6de906cc4a12b0e0de917d07aabe101a5ffc4b01",
    },
}

GLM_53 = "z-ai/glm-5.3"
# cell: (block, model Poet requested, model run, reasoning): reasoning is None for the
# provider default, "off" or "low". z-ai/glm-5.3 has no
# strict-ZDR evaluation route, so its cell runs the nearest admitted open model.
# A model may run in more than one cell; each cell's frozen request hashes differ,
# and the gateway finds the cell from the exact request. Cells are never edited
# once registered: kimi and mistral (911) keep their paid history.
CELLS: Dict[str, Tuple[str, str, str, Optional[str]]] = {
    "mini": ("anchors", ranked_campaign.MINI, ranked_campaign.MINI, "off"),
    "kimi": ("anchors", ranked_campaign.KIMI_K31_PRO, ranked_campaign.KIMI_K31_PRO, None),
    "mistral": ("anchors", GLM_53, ranked_campaign.MISTRAL_LARGE_4, None),
    "flash": ("anchors", ranked_campaign.DEEPSEEK_V41_FLASH, ranked_campaign.DEEPSEEK_V41_FLASH, None),
    "luna": ("closed_eval", ranked_campaign.LUNA, ranked_campaign.LUNA, None),
    "sol": ("closed_eval", ranked_campaign.SOL, ranked_campaign.SOL, None),
    "kimi_off": ("anchors", ranked_campaign.KIMI_K31_PRO, ranked_campaign.KIMI_K31_PRO, "off"),
    "mistral_off": ("anchors", GLM_53, ranked_campaign.MISTRAL_LARGE_4, "off"),
    "mistral_low": ("anchors", GLM_53, ranked_campaign.MISTRAL_LARGE_4, "low"),
}
ROSTERS = tuple(CELLS)

RESPONSE_SCHEMA: Dict[str, Any] = {
    "type": "json_schema",
    "json_schema": {
        "name": "email_rl_draft",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "subject": {"type": "string"},
                "body": {"type": "string"},
                "sources": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["subject", "body", "sources"],
            "additionalProperties": False,
        },
    },
}
RESPONSE_SCHEMA_SHA256 = digest(RESPONSE_SCHEMA)
SYSTEM_INSTRUCTION = (
    "You write one sales email as the sender the user describes. Use only the facts "
    "the user gives, follow every rule in the message, and return only the requested "
    "JSON object."
)


def max_tokens(cell: str) -> int:
    _, _, model, reasoning = CELLS[cell]
    if reasoning == "off":
        return MAX_OUTPUT_TOKENS
    if reasoning == "low":
        return LOW_REASONING_MAX_TOKENS
    return max(MAX_OUTPUT_TOKENS, ranked_campaign.gtm_workflow_max_tokens(model))


def routes(cell: str) -> Dict[str, str]:
    model = CELLS[cell][2]
    return {model: ranked_campaign.ALL_ROUTES[model]}


def poet_cell(cell: str) -> str:
    block, requested, _, _ = CELLS[cell]
    return f"{block}.{requested}"


def _fingerprint(value: Any) -> str:
    # node/email_rl_briefs.py's _fingerprint: json.dumps(sort_keys=True), default separators.
    return sha256(json.dumps(value, sort_keys=True).encode("utf-8")).hexdigest()


def request_id(cell: str, brief_id: str) -> str:
    """Poet's request ID for this cell and brief (the ``id`` in requests.jsonl)."""
    return _fingerprint([GENERATOR_REVISION, SEED, poet_cell(cell), brief_id])


def block_briefs(block: str) -> List[str]:
    """Brief IDs in Poet's block order."""
    sizes = dict(SPLIT_SIZES)
    return [f"ER-{split}-{i:04d}" for split in BLOCKS[block]["splits"] for i in range(sizes[split])]


def _ordinals() -> Dict[str, int]:
    sizes, offset, out = dict(SPLIT_SIZES), 0, {}
    for split, _ in SPLIT_SIZES:
        for i in range(sizes[split]):
            out[f"ER-{split}-{i:04d}"] = offset + i + 1
        offset += sizes[split]
    return out


_ORDINAL = _ordinals()
_BRIEF = {f"ER-s{n}": brief for brief, n in _ORDINAL.items()}


def scenario_for(brief_id: str) -> str:
    """The pack scenario ID: ER-s1..400 train, ER-s401..450 val, ER-s451..600 test."""
    return f"ER-s{_ORDINAL[brief_id]}"


def brief_for(scenario_id: str) -> str:
    return _BRIEF[scenario_id]


@lru_cache(maxsize=1)
def frozen() -> Dict[str, Any]:
    raw = json.loads(FROZEN_PATH.read_text(encoding="utf-8"))
    if raw.get("source") != SOURCE or set(raw.get("cells", {})) != set(CELLS):
        raise ValueError("email RL frozen requests differ from this module")
    for name, block in BLOCKS.items():
        if raw["blocks"].get(name) != {"requests_sha256": block["requests_sha256"],
                                       "review_sha256": block["review_sha256"]}:
            raise ValueError("email RL frozen block digests differ")
    return raw


def slot_briefs(cell: str) -> List[str]:
    """Brief IDs in slot order: the cell's Poet canary first, then Poet's order."""
    canary = frozen()["cells"][cell]["canary"]
    order = block_briefs(CELLS[cell][0])
    if canary not in order:
        raise ValueError("email RL canary is outside its block")
    return [canary] + [b for b in order if b != canary]


@lru_cache(maxsize=None)
def slot_hashes(cell: str) -> Tuple[str, ...]:
    hashes = tuple(frozen()["cells"][cell]["request_sha256"])
    if len(hashes) != len(block_briefs(CELLS[cell][0])) or len(set(hashes)) != len(hashes):
        raise ValueError("email RL frozen request hashes are incomplete")
    return hashes


@lru_cache(maxsize=1)
def request_index() -> Dict[Tuple[str, str], Tuple[str, str]]:
    """(model, frozen request SHA-256) -> (cell, scenario ID). Every frozen request belongs to one cell."""
    index: Dict[Tuple[str, str], Tuple[str, str]] = {}
    for cell in CELLS:
        model = CELLS[cell][2]
        for brief, request_hash in zip(slot_briefs(cell), slot_hashes(cell)):
            if (model, request_hash) in index:
                raise ValueError("email RL frozen request is shared by two cells")
            index[(model, request_hash)] = (cell, scenario_for(brief))
    return index


def request_for(cell: str, prompt: str) -> Dict[str, Any]:
    """The frozen chat request for one brief's rendered Poet prompt."""
    from lab_arena.evaluation_request_options import REASONING_OFF, with_options
    from lead_order_vault.vault import check_evaluation_body

    _, _, model, reasoning = CELLS[cell]
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("email RL prompt is empty")
    request = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_INSTRUCTION},
            {"role": "user", "content": prompt},
        ],
        "response_format": RESPONSE_SCHEMA,
        "max_tokens": max_tokens(cell),
        "provider": ranked_campaign.provider_policy(model),
        "usage": {"include": True},
    }
    if reasoning:
        return with_options(request, {"off": REASONING_OFF, "low": {"reasoning": {"effort": "low"}}}[reasoning])
    check_evaluation_body(request, len(ranked_campaign.wire_bytes(request)))
    return request


def request_hash(request: Mapping[str, Any]) -> str:
    return sha256(ranked_campaign.wire_bytes(request)).hexdigest()


def read_block(directory: Path, block: str) -> Dict[str, str]:
    """Poet request ID -> rendered prompt, after checking the block's pinned digest."""
    path = Path(directory) / "requests.jsonl"
    requests: Dict[str, Any] = {}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            uid = row.pop("id")
            if uid in requests:
                raise ValueError("duplicate email RL request ID")
            requests[uid] = row
    if _fingerprint(requests) != BLOCKS[block]["requests_sha256"]:
        raise ValueError("email RL block differs from its pinned digest")
    prompts = {}
    for uid, row in requests.items():
        if set(row) != {"instruction", "input", "tools"} or row["input"] or row["tools"]:
            raise ValueError("email RL request is not a single-turn prompt")
        prompts[uid] = row["instruction"]
    return prompts


def inputs_directory(inputs: Path, block: str) -> Path:
    return Path(inputs) / INPUTS_SUBDIR / BLOCKS[block]["requests_sha256"]


@lru_cache(maxsize=4)
def _installed(directory: str, block: str) -> Dict[str, str]:
    return read_block(Path(directory), block)


def installed_prompt(inputs: Optional[Path], cell: str, slot: int) -> str:
    if inputs is None:
        raise ValueError("email RL evaluation requires its private block")
    block = CELLS[cell][0]
    prompts = _installed(str(inputs_directory(inputs, block)), block)
    return prompts[request_id(cell, slot_briefs(cell)[slot])]


def freeze(blocks: Mapping[str, Path], canaries: Mapping[str, str]) -> Dict[str, Any]:
    """Build email_rl_requests.json from the private blocks. canaries: cell -> brief ID."""
    prompts = {name: read_block(path, name) for name, path in blocks.items()}
    cells = {}
    for cell in CELLS:
        block = CELLS[cell][0]
        order = block_briefs(block)
        canary = canaries[cell]
        hashes = [request_hash(request_for(cell, prompts[block][request_id(cell, brief)]))
                  for brief in [canary] + [b for b in order if b != canary]]
        cells[cell] = {"canary": canary, "request_sha256": hashes}
    return {
        "source": SOURCE,
        "blocks": {name: {"requests_sha256": b["requests_sha256"], "review_sha256": b["review_sha256"]}
                   for name, b in BLOCKS.items()},
        "cells": cells,
    }


def manifest(cell: str) -> Dict[str, Any]:
    block, requested, model, reasoning = CELLS[cell]
    briefs = slot_briefs(cell)
    return {
        "schema": SCHEMA,
        "id": f"email-rl-{cell}-v1",
        "roster": cell,
        "mode": "live",
        "block": block,
        "block_requests_sha256": BLOCKS[block]["requests_sha256"],
        "block_review_sha256": BLOCKS[block]["review_sha256"],
        "generator_revision": GENERATOR_REVISION,
        "requested_model": requested,
        "cases": [{"scenario_id": scenario_for(brief), "brief_id": brief} for brief in briefs],
        "arms": [{
            "id": model.split("/", 1)[1],
            "model": model,
            "role": "evaluation",
            "repeats": 1,
            "reasoning_effort": reasoning or "default",
            "max_tokens": max_tokens(cell),
            "budget_microusd": CAP_MICROUSD,
        }],
        "revisions": {model: ranked_campaign.REVISIONS[model]},
        "routes": routes(cell),
        "action_schema_sha256": RESPONSE_SCHEMA_SHA256,
        "system_sha256": digest(SYSTEM_INSTRUCTION),
        "protocol_sha256": digest([[brief, h] for brief, h in zip(briefs, slot_hashes(cell))]),
        "payment_rule": POOL_PAYMENT_RULE,
        "terms_sha256": POOL_TERMS_HASH,
    }


@lru_cache(maxsize=16)
def batch_id(cell: str) -> str:
    return "pool-" + digest(manifest(cell))


def roster_for_batch(bid: str) -> str:
    for cell in ROSTERS:
        if bid == batch_id(cell):
            return cell
    raise ValueError("unregistered email RL batch")


def load(raw: Mapping[str, Any]):
    from lab_arena.collection_experiment import Experiment

    if raw.get("schema") != SCHEMA:
        raise ValueError("unrecognized email RL schema")
    cell = str(raw.get("roster") or "")
    if cell not in CELLS:
        raise ValueError("unknown email RL roster")
    bid = batch_id(cell)
    if dict(raw) != manifest(cell) or digest(raw) != bid[5:] or raw.get("terms_sha256") != POOL_TERMS_HASH:
        raise ValueError("email RL pack differs from its frozen measurement")
    slots = tuple((case, arm, 1) for case in raw["cases"] for arm in raw["arms"])
    identity = bid[5:]
    policy = judge.BatchPolicy(bid, identity, raw["protocol_sha256"])
    return Experiment(dict(raw), "sha256:" + identity, bid, routes(cell), slots, policy)


def assigned(spec: Any, job: Mapping[str, Any]) -> None:
    slot = job["slot"]
    if type(slot) is not int or not 0 <= slot < len(spec.slots):
        raise ValueError("unassigned email RL slot")
    case, arm, _ = spec.slots[slot]
    if (
        job["batch_id"], job["mode"], job["harness_commit"], job["scenario_id"], job["model"], job["budget_microusd"],
    ) != (spec.batch_id, "live", SOURCE, case["scenario_id"], arm["model"], CAP_MICROUSD):
        raise ValueError("email RL lease differs from the frozen slot")


def parse_draft(raw_content: str) -> Dict[str, Any]:
    parsed = json.loads(raw_content)
    if (
        not isinstance(parsed, dict)
        or set(parsed) != {"subject", "body", "sources"}
        or not isinstance(parsed["subject"], str)
        or not isinstance(parsed["body"], str)
        or not isinstance(parsed["sources"], list)
        or any(not isinstance(source, str) for source in parsed["sources"])
    ):
        raise ValueError("email RL draft does not match its schema")
    return parsed


def choice(reply: Mapping[str, Any]) -> Dict[str, Any]:
    picks = reply["choices"]
    if len(picks) != 1 or picks[0].get("finish_reason", "stop") != "stop":
        raise ValueError("incomplete email RL draft")
    return parse_draft(picks[0]["message"]["content"])


def run(
    spec: Any,
    inputs: Optional[Path],
    intake: Any,
    database: Any,
    objects: Any,
    transport: Any,
    pricing: Any,
    owner_lookup: Any,
    epoch: Any,
    before_claim: Any = None,
    on_settled: Any = None,
) -> int:
    from functools import partial

    from lab_arena import collection_logging
    from lab_arena.collection_broker import CollectionBroker
    from lab_arena.collection_experiment import finish_pool_job
    from lab_arena.collection_pool import job_reward_rate
    from lab_arena.collection_prices import claim_at_current_price
    from lab_arena.collection_workflow import store_artifact

    job, prices = claim_at_current_price(partial(intake.claim_pool, spec, SOURCE), pricing, before_claim=before_claim)
    if not job:
        return 0
    saved: Dict[str, Any] = {}
    record_ref: Optional[Mapping[str, Any]] = None

    def keep(draft: Any, elapsed_ms: Optional[int], error: Optional[str]) -> Mapping[str, Any]:
        cell = spec.raw["roster"]
        brief = brief_for(job["scenario_id"])
        block, requested, model, _ = CELLS[cell]
        return store_artifact(
            objects,
            spec.batch_id,
            job["job_id"],
            ARTIFACT_KIND,
            dict(
                saved,
                job_id=job["job_id"],
                batch_id=spec.batch_id,
                slot=job["slot"],
                cell=cell,
                block=block,
                poet_cell=poet_cell(cell),
                request_id=request_id(cell, brief),
                brief_id=brief,
                requested_model=requested,
                model=model,
                draft=draft,
                parsed=draft is not None,
                elapsed_ms=elapsed_ms,
                error=error,
            ),
        )

    try:
        assigned(spec, job)
        if job_reward_rate(job) != 13000:
            raise ValueError("email RL evaluation requires the signed 1.30x reward rate")
        if job["price_microusd"] != 0 or owner_lookup(job["miner_hotkey"]).coldkey != job["owner_coldkey"]:
            raise ValueError("unexpected email RL funding owner or quote")
        cell = spec.raw["roster"]
        brief = brief_for(job["scenario_id"])
        expected = slot_hashes(cell)[job["slot"]]
        body = request_for(cell, installed_prompt(inputs, cell, job["slot"]))
        if request_hash(body) != expected:
            raise ValueError("email RL request differs from its frozen hash")
        adapter = CollectionBroker(intake, database, transport, job, prices, routes=spec.routes, objects=objects)

        def record(request_id_, req_hash, resp_hash, status, charge, generation_id, wire, response, *, vault_receipt=None):
            if (
                request_id_ != "eval-0"
                or req_hash != expected
                or req_hash != sha256(wire).hexdigest()
                or resp_hash != sha256(response).hexdigest()
                or status != 200
                or not generation_id
                or type(charge) is not int
                or not 0 < charge <= CAP_MICROUSD
                or saved
            ):
                raise ValueError("unverified original email RL exchange")
            saved.update(
                request_sha256=req_hash,
                response_sha256=resp_hash,
                cost_microusd=charge,
                generation_id=generation_id,
                response=response.decode("utf-8"),
            )

        adapter.record_exchange = record
        start = monotonic_ns()
        result = adapter.email_rl_draft(body)
        elapsed_ms = (monotonic_ns() - start) // 1_000_000
        try:
            draft: Any = choice(result)
        except (ValueError, KeyError, TypeError):
            if job["slot"] < 2:
                raise
            draft = None
        usage = adapter.usage()
        if (
            not saved
            or json.loads(saved["response"]) != result
            or usage["settled_microusd"] != saved["cost_microusd"]
            or usage["inflight_calls"]
            or usage["reserved_or_uncertain_microusd"]
            or usage["providers"] != {"openrouter": {"used": 1, "inflight": 0}}
        ):
            raise ValueError("email RL exchange differs from original settled calls")
        record_ref = keep(draft, elapsed_ms, None)
    except Exception as exc:
        # Keep every paid reply, including a canary that failed to parse or settle, before failing the job.
        if saved and record_ref is None:
            try:
                record_ref = keep(None, None, f"{type(exc).__name__}: {exc}"[:500])
            except Exception:
                record_ref = None
        finish_pool_job(intake, database, job, "failed", {}, record_ref["sha256"] if record_ref else None, epoch)
        if on_settled:
            on_settled("failed")
        raise
    quality = {"training_status": "evaluation_only", "payment_rule": POOL_PAYMENT_RULE}
    try:
        finish_pool_job(intake, database, job, "accepted", quality, record_ref["sha256"], epoch)
    except (collection_logging.PromptStored, collection_logging.PromptCheckUnavailable):
        finish_pool_job(intake, database, job, "failed", {}, record_ref["sha256"], epoch)
        if on_settled:
            on_settled("failed")
        raise
    if on_settled:
        on_settled("accepted")
    return 1


def attempts(jobs: List[Mapping[str, Any]], objects: Any, cell: str) -> List[Dict[str, Any]]:
    """One attempt row per job for Poet's ``gtm_inference.py --ingest-attempts``, failures included."""
    from lab_arena.collection_workflow import read_artifact

    spec = load(manifest(cell))
    hashes = slot_hashes(cell)
    rows = []
    for job in sorted(jobs, key=lambda j: (j["slot"], str(j.get("created_at") or ""))):
        assigned(spec, job)
        brief = brief_for(job["scenario_id"])
        row: Dict[str, Any] = {
            "request_id": request_id(cell, brief),
            "scenario_id": brief,
            "collection_scenario_id": job["scenario_id"],
            "collection_job_id": job["job_id"],
            "batch_id": job["batch_id"],
            "slot": job["slot"],
            "cell": cell,
            "poet_cell": poet_cell(cell),
            "requested_model": CELLS[cell][1],
            "model": job["model"],
            "model_revision": ranked_campaign.REVISIONS[job["model"]],
            "status": job["status"],
            "finished_at": job.get("finished_at"),
            "training_ok": False,
        }
        if job.get("artifact_sha256"):
            artifact = read_artifact(
                objects, spec.batch_id, job["job_id"], ARTIFACT_KIND, {"sha256": job["artifact_sha256"]}, 2_000_000
            )
            if (
                (artifact["job_id"], artifact["batch_id"], artifact["slot"], artifact["model"], artifact["brief_id"])
                != (job["job_id"], spec.batch_id, job["slot"], job["model"], brief)
                or artifact["request_sha256"] != hashes[job["slot"]]
                or sha256(artifact["response"].encode()).hexdigest() != artifact["response_sha256"]
            ):
                raise ValueError("email RL artifact differs from its job")
            row.update(
                microusd=artifact["cost_microusd"],
                billing_complete=True,
                generation_id=artifact["generation_id"],
                request_sha256=artifact["request_sha256"],
                response_sha256=artifact["response_sha256"],
                response=artifact["response"],
                draft=artifact["draft"],
                elapsed_ms=artifact["elapsed_ms"],
                error=artifact.get("error"),
                artifact_sha256=job["artifact_sha256"],
            )
        if job["status"] not in ("accepted", "running", "ready"):
            # Poet reads "failed"; the collection status stays alongside it.
            row.update(status="failed", collection_status=job["status"])
            row.setdefault("billing_complete", False)
        rows.append(row)
    return rows
