"""Sales 1000 dev1. Local preparation and replay only, with no lease or transport authority."""

from copy import deepcopy
from functools import lru_cache
from hashlib import sha256
import json

from lab_arena import broker, ranked_campaign as ranked
from lab_arena.collection_pool import job_reward_rate
from lab_arena.collection_prices import SALES_SOL_ROUTES
from lab_arena.collection_sales_studies import OPUS_COMPARISONS, OPUS_ROUTING, STUDIES, approved_opus_batch, opus_caps
from lead_order_vault import trust, vault
from lead_order_vault.envelope import RECEIPT_SCHEMA

TEMPLATES = "876079426c8c3dd3acf51f8a65cee917498db750884010dcf5db24be8ef42404"
DESIGN = "c28a087e3d2dae90a6d3c592a4eb9529b7751d93bd7cb2e42611c97e38f37265"


CORRECTED = ("f4a6c6f784095b1ebbdcf47fd723d34d4b1b9346499be0983bdf032d3988106d",
             "c2efe14122baf446b7c3cecdc1eb3bcc1b3791d52183a1eadf9c56095b7fa6db")
CORRECTION_SOURCE = "710f23f26484a49f71d22547100812c91faeea7a"
# Later single-model arms on the corrected cases. Each keeps its own assignments, design and folder,
# so adding one never changes an earlier batch.
ARMS = {
    ranked.LUNA: (
        "72eba5c9d3d26a1bf5023ce246702487e34e694dcc2e9c995868bc627e95d93b",
        "229895fbdd5d44ca9cff7c84adf0884167612e99340d0c7090da54b09b5aa228",
    ),
    ranked.ASTRA: (
        "87faa89343b462392eee7538d9aaf5749dddf6a6451479ba28a9ee3b99f12fc0",
        "d1591058bc748bdbcf8e4549e62ccc1d8a4b256b03311dec4ce9c558f8225ef1",
    ),
    ranked.KIMI_K31_PRO: (
        "537069d492ea03e9efc0c172917d2ee450d5d6aee9c1ef639ace12573d3521a0",
        "1560a22fa451863f95961d7e2aa25ce55cec76665b2ef8613316c4f4cf6e1b13",
    ),
    ranked.GLM_54: (
        "b1ac7dfbf69f3458eab34b417a3376af3beaf020680122d473e06476dd58d562",
        "49364a7eeddebd96a51bb8c142d10e00053d7b623cf157a9f23ec262b8ec2cfa",
    ),
    ranked.MISTRAL_5_FLASH: (
        "689fa3198602d15e91aa5816f31ecbfbd7413c382eeafdfd1aea0a123bae77bb",
        "8430e9a82dfffd1391dbdf76f265b90d3893eba6360d350124c2aaf0c7556c1e",
    ),
    ranked.SOL: (
        "8997edf72319e0ddd97d628c01567c3b2367def40c9b30abb529be186f175dfe",
        "152e14cf12025e2cfbc155bf9509dee5f66b605e8625f796948e34c45282692a",
    ),
    ranked.OPUS_56: (
        "3beb1424cdb35df1f5bb7527cb2dd4be86dcf768169bc2207ce0001d4be832fe",
        "e7fbf4280094ee583a053f225170ebf64c6eb41ab917c092eb057259422e1767",
    ),
    ranked.FABLE: (
        "d5907caa5964495bb5ecc4d84db7e157be662f5f43fc614b291bc6e127b079c3",
        "c9e517345a14022fe609bbf9d5563e21ff44d62bfa0f1ef111b492721c356643",
    ),
    ranked.QWEN4_35B: (
        "08160560680f07e03be440e4cbbd6e357b0e17df2b4440bdf9fd03f6ef3ae61a",
        "4b905a065ea1865d0f431b7796ee1b620d1f74912d5eab9e6b92d04719e907f0",
    ),
    ranked.GLM_53_FLASH: (
        "0e2edba1dc3a950a2c5a144c64408ee21b4797e760678cdad169aa63d17189f3",
        "28fdafad22e707b1ba41848ebac28f3c3397476d51d5837f1041c8ae12f5f371",
    ),
}

# GLM 5.4's first registration stopped at its opening pairs: the gateway could not price its route and refused all
# ten before sending. Its second registration has new assignments and batches, so it reads its own folder.
ATTEMPTS = {ranked.GLM_54: "-2"}


LOW_REASONING = {"effort": "low", "exclude": False}
CONFIRM = "opus-confirm-1315"
LOW_REASONING_ARMS = (ranked.ASTRA, ranked.FABLE)
OPUS_MEDIUM = {"effort": "medium", "exclude": False}


def policy(model):
    """The provider block an arm sends. Sol leaves its default route for its Sales 1000 allowance, and
    GLM 5.3 Flash for a higher-precision one, at that route's own price ceiling.

    Opus 5.6 and Fable 5.2 have no zero-retention provider. Their requests say so, and the vault forwards
    them only once ``check_claim`` has approved that. Another such model needs only a gateway registration.
    """
    retained = next((routes for routes in ranked.SALES_RETAINED_ROUTES if model in routes), None)
    if retained is not None:
        return {"only": [retained[model]], "zdr": False, "data_collection": "deny", "allow_fallbacks": False,
                "require_parameters": True, "max_price": ranked.max_price(model)}
    base = ranked.provider_policy(model)
    route = {**SALES_SOL_ROUTES, **ranked.SALES_GLM53_FLASH_ROUTES}.get(model)
    return base if route is None else {**base, "only": [route], "max_price": ranked.max_price(model, route)}


def _require(ok, reason):
    if not ok:
        raise ValueError(reason)


def _unique(pairs):
    obj = dict(pairs)
    _require(len(pairs) == len(obj), "repeated response field")
    return obj


def _invalid(value):
    raise ValueError("invalid constant")


def _parse(text):
    return json.loads(text, object_pairs_hook=_unique, parse_constant=_invalid)


def _continues(turn, text):
    """Only the mechanical gate affects continuation. Never send grades or reviewer votes."""
    try:
        obj = _parse(text)
        if type(obj) is not dict or obj.keys() != turn["checks"].keys():
            return False
        for name, rule in turn["checks"].items():
            value = obj[name]
            if rule["mode"] == "writing":
                if type(value) is not str or not 1 <= len(value.split()) <= rule["limit"]:
                    return False
                continue
            if rule["mode"] == "set":
                if type(value) is not list or any(type(x) is not str for x in value):
                    return False
                value = sorted(value)
            if ranked.digest(value) != rule["expected"]:
                return False
        return True
    except (ValueError, TypeError, RecursionError, UnicodeError):
        return False


def _body(arm, messages, turn, index, *, study=None):
    model = arm["model"]
    _require(
        arm["revision"] == ranked.REVISIONS[model] and arm["policy"] == policy(model),
        "sales endpoint drift",
    )
    body = dict(
        model=model,
        provider=policy(model),
        usage={"include": True},
        max_tokens=8192,
        messages=list(messages),
        response_format=dict(
            type="json_schema",
            json_schema=dict(name="sales_workflow", strict=True, schema=deepcopy(turn["schema"])),
        ),
    )
    # Only a design that pins a setting sends one. Every earlier arm keeps the provider default.
    if study in OPUS_COMPARISONS:
        _require(model == ranked.OPUS_56 and ranked.digest(arm.get("reasoning")) == ranked.digest(OPUS_MEDIUM),
                 "Opus comparison reasoning drift")
        if study == CONFIRM:
            _require(index == 0 and len(messages) == 1 and messages[0]["role"] == "user"
                     and turn["schema"] is None and turn["checks"] == {}, "invalid confirm wire")
            del body["response_format"]
        body["reasoning"] = dict(OPUS_MEDIUM)
    elif "reasoning" in arm:
        _require(model in LOW_REASONING_ARMS and arm["reasoning"] == LOW_REASONING, "sales reasoning drift")
        body["reasoning"] = dict(arm["reasoning"])
    else:
        _require(model not in LOW_REASONING_ARMS, "sales reasoning drift")
    vault.check_evaluation_body(body, len(ranked.wire_bytes(body)))
    # A later study may pin a larger first request. Its own per-turn price caps then cover it.
    allowance = arm.get("input_bytes", 6144)
    _require(broker.bounded_input_tokens(body) <= allowance + index * 8192, "sales history exceeds reservation")
    return body


def _prior(arm, body, event, index, identity, job):
    """Replay the native journal and check the original signed exchange, never caller-supplied text."""
    request_id = f"eval-{index}"
    doc = trust.verify_signed(identity, event["vault_receipt"])
    raw = event["response"].encode("utf-8")
    charge = event["cost_microusd"]
    _require(
        doc["schema"] == RECEIPT_SCHEMA
        and doc["provider"] == "openrouter"
        and doc["method"] == "POST"
        and doc["outcome"] == "response"
        and doc["response_status"] == 200
        and doc["standing_job"] == job["job_id"]
        and doc["miner_hotkey"] == job["miner_hotkey"]
        and doc["standing_request"] == event["id"] == request_id
        and doc["request_sha256"] == event["request_sha256"] == ranked.digest(body)
        and doc["response_sha256"] == event["response_sha256"] == sha256(raw).hexdigest()
        and type(charge) is int
        and 0 < charge <= arm["per_turn_provider_microusd"][index],
        "unbound sales exchange",
    )
    reply = _parse(raw)
    _require(
        reply["model"] in (arm["model"], arm["revision"])
        and doc["generation_id"] == event["generation_id"] == reply["id"],
        "sales provider drift",
    )
    binding = vault._evaluation_response_binding(body["messages"], raw)
    if not binding:
        return None
    _require(all(doc.get(k) == v for k, v in binding.items()), "unbound sales transcript")
    (pick,) = reply["choices"]
    message = pick["message"]
    if (
        reply.get("error")
        or pick.get("error")
        or pick.get("finish_reason") != "stop"
        or pick.get("native_finish_reason") in ("length", "max_tokens", "content_filter")
        or any(message.get(k) for k in ("refusal", "tool_calls", "function_call"))
    ):
        return None
    return message["content"]


def _receipt_plan(batch, wave, depth, scenarios, model, cap):
    """One serializer for the private offer and its public slot projection."""
    from scripts.collection_queue_receipts import prepare
    from scripts.collection_scorecard import windows

    for start, stop in windows(len(scenarios)):
        rows = [[batch, i, scenarios[i], model, 1, cap] for i in range(start, stop)]
        doc, summary = prepare(f"sales-1000-dev1-{batch[5:21]}-{start}-{stop}", rows)
        yield wave, depth, doc, summary


def opus_plan(name):
    """Rebuild only public receipts. Never select, grant access or return a case."""
    _, prefix, count = OPUS_COMPARISONS[name]
    batch, = STUDIES[name]["batches"]
    _require(approved_opus_batch(batch, ranked.OPUS_56), "unapproved Opus batch")
    caps = opus_caps(name)
    scenarios = [f"{prefix}w1d{len(caps)}-s{i+1}" for i in range(count)]
    return _receipt_plan(batch, 1, len(caps), scenarios, ranked.OPUS_56, sum(caps))



class SalesWorkflows:
    """Verify both private input and public design before opening a workflow."""

    def __init__(self, templates, design):
        self._binding = sha256(templates).hexdigest(), sha256(design).hexdigest()
        _require(
            self._binding in ((TEMPLATES, DESIGN), CORRECTED, *ARMS.values(), *map(_pins, STUDIES)),
            "sales study differs",
        )
        data, plan = _parse(templates), _parse(design)
        _require(data["suite"] == plan["suite_sha256"], "sales suite differs")
        self._system = data["system"]
        self._cases = data["cases"]
        self._arms = {a["model"]: a for a in plan["arms"]}
        self._positions = {
            key: (model, i) for model, keys in data["assignments"].items() for i, key in enumerate(keys)
        }
        arm = next((model for model, pins in ARMS.items() if pins == self._binding), None)
        _require(arm is None or set(self._arms) == set(data["assignments"]) == {arm}, "sales arm differs")
        self._study = next((name for name in STUDIES if _pins(name) == self._binding), None)
        count = 6000 if arm is None else 1000
        if self._study is not None:
            matched = STUDIES[self._study]
            _require(set(self._arms) == set(data["assignments"]) == set(matched["models"])
                     and {len(keys) for keys in data["assignments"].values()} == {len(self._cases)},
                     "sales study models or cases differ")
            count = sum(matched["batches"].values())
            if self._study in OPUS_COMPARISONS:
                self._opus_design = plan
                _, prefix, size = OPUS_COMPARISONS[self._study]
                caps = opus_caps(self._study)
                _require(matched["models"] == [ranked.OPUS_56] and len(plan["arms"]) == 1
                         and matched["prefix"] == plan["prefix"] == prefix and count == size
                         and all(type(c["wave"]) is int and c["wave"] == 1 and len(c["turns"]) == len(caps)
                                 for c in self._cases),
                         "Opus comparison roster differs")
                if self._study == CONFIRM:
                    _require(self._system is None and all(c["turns"][0]["schema"] is None
                             and c["turns"][0]["checks"] == {} for c in self._cases), "confirm template differs")
                arm = self._arms[ranked.OPUS_56]
                _require(arm["input_bytes"] == 6144 and ranked.digest(arm["per_turn_provider_microusd"]) == ranked.digest(caps)
                         and plan["output_limit"] == 8192 and plan["reasoning"] == "medium"
                         and arm["assignment_digest"] == ranked.digest(data["assignments"][ranked.OPUS_56]),
                         "Opus comparison limits differ")
            else:
                _require(ranked.OPUS_56 not in self._arms, "unregistered Opus comparison")
        _require(len(self._positions) == count, "sales assignment collision")
        first = [
            "sha256:"
            + ranked.digest(
                ([dict(role="user", content=c["turns"][0]["user"])] if self._study == CONFIRM else
                 [dict(role="system", content=self._system), dict(role="user", content=c["turns"][0]["user"])])
            )
            for c in self._cases
        ]
        self.openings = {(m, first[i]): k for k, (m, i) in self._positions.items()}
        _require(len(self.openings) == len(self._positions), "ambiguous sales opening")
        self._slots = {}
        self._manifests_by_batch = {}
        for manifest in self.manifests():
            batch = "pool-" + ranked.digest(manifest)
            self._manifests_by_batch[batch] = manifest
            (arm,) = manifest["arms"]
            for slot, row in enumerate(manifest["cases"]):
                self._slots[row["assignment"]] = dict(
                    batch_id=batch,
                    slot=slot,
                    scenario_id=row["scenario_id"],
                    model=arm["model"],
                    price_microusd=0,
                    budget_microusd=arm["budget_microusd"],
                    harness_commit=manifest["source"],
                    mode="live",
                    attempt=1,
                )

    def check_slot(self, assignment, job):
        expected = self._slots[assignment]
        _require(
            all(type(job.get(k)) is type(v) and job[k] == v for k, v in expected.items())
            and job_reward_rate(job) == 13000,
            "sales lease mismatch",
        )

    def next_body(self, assignment, *, wave, job, exchanges, identity):
        """Given a native assignment and all journaled turns, prepare only the next request.

        The caller must independently authenticate the job, the vault identity and
        the complete ordered journal against the live lease before every call.
        """
        model, i = self._positions[assignment]
        case, arm = self._cases[i], self._arms[model]
        self.check_slot(assignment, job)
        _require(type(wave) is int and case["wave"] == wave, "sales wave mismatch")
        _require(len(exchanges) <= len(case["turns"]), "extra sales exchange")
        messages = [] if self._study == CONFIRM else [dict(role="system", content=self._system)]
        generations = set()
        for index, turn in enumerate(case["turns"]):
            messages.append(dict(role="user", content=turn["user"]))
            body = _body(arm, messages, turn, index, study=self._study)
            if index == len(exchanges):
                return body
            event = exchanges[index]
            text = _prior(arm, body, event, index, identity, job)
            _require(event["generation_id"] not in generations, "duplicate sales generation")
            generations.add(event["generation_id"])
            if text is None or not _continues(turn, text):
                _require(index + 1 == len(exchanges), "exchange after failed checkpoint")
                return None
            messages.append(dict(role="assistant", content=text))
        return None

    def manifests(self):
        """Separate depth groups keep the funded job cap exact, including uneven tails."""
        from lab_arena.collection_pool import POOL_PAYMENT_RULE, POOL_TERMS_HASH

        groups = {}
        for key, (model, i) in self._positions.items():
            case = self._cases[i]
            group = case["wave"], len(case["turns"]), model
            slots = groups.setdefault(group, [])
            prefix = "Sales1000" if self._study is None else STUDIES[self._study]["prefix"]
            scenario = f"{prefix}w{group[0]}d{group[1]}-s{len(slots)+1}"
            slots.append(dict(scenario_id=scenario, assignment=key))
        for (wave, depth, model), cases in sorted(groups.items()):
            arm = self._arms[model]
            cap = sum(arm["per_turn_provider_microusd"][:depth])
            raw = dict(
                schema="sales-1000-dev1",
                id=f"sales1000-w{wave}-d{depth}-{model.split('/')[1]}",
                mode="live",
                reward_rate_bps=13000,
                wave=wave,
                depth=depth,
                source="c7fab17b6708110abda957b454477eb520f6909c",
                templates_sha256=TEMPLATES,
                design_sha256=DESIGN,
                protocol_sha256=ranked.digest(cases),
                cases=cases,
                arms=[
                    dict(
                        id=model.split("/")[1],
                        model=model,
                        role="evaluation",
                        repeats=1,
                        max_tokens=8192,
                        budget_microusd=cap,
                    )
                ],
                revisions={model: arm["revision"]},
                routes={model: arm["policy"]["only"][0]},
                payment_rule=POOL_PAYMENT_RULE,
                terms_sha256=POOL_TERMS_HASH,
            )
            # The correction never creates an alternative identity for a pilot slot.
            if wave > 1 and self._binding == CORRECTED or self._binding in ARMS.values():
                raw.update(source=CORRECTION_SOURCE, templates_sha256=self._binding[0], design_sha256=self._binding[1])
            if self._study is not None:
                raw.update(id=f"{self._study}-w{wave}-d{depth}-{model.split('/')[1]}", source=STUDIES[self._study]["source"],
                           templates_sha256=self._binding[0], design_sha256=self._binding[1])
            yield raw

    def plan(self):
        """Canonical native queue receipts. These carry no approval or selection authority."""
        for manifest in self.manifests():
            batch = "pool-" + ranked.digest(manifest)
            (arm,) = manifest["arms"]
            yield from _receipt_plan(batch, manifest["wave"], manifest["depth"],
                                     [row["scenario_id"] for row in manifest["cases"]],
                                     arm["model"], arm["budget_microusd"])

    def verify_opus(self, batch, requests):
        """Bind every reconstructed body to the sealed order under the deployment locks."""
        name = self._study
        card, prefix, count = OPUS_COMPARISONS[name]
        model = ranked.OPUS_56
        _require(approved_opus_batch(batch, model) and set(self._manifests_by_batch) == {batch}
                 and len(requests) == len(self._slots) == count, "Opus manifest or coverage changed")
        design = self._opus_design
        ordered = sorted(self._slots, key=lambda k: self._slots[k]["slot"])
        caps = opus_caps(name)
        depth, cap = len(caps), sum(caps)
        limits = dict(assignments=count, requests=count * depth, provider_microusd=count * cap,
                      emissions_microusd=count * ((13 * cap + 9) // 10))
        _require(ranked.digest([dict(wave=1, **limits)]) == ranked.digest(design["wave_limits"])
                 and all(type(design[k]) is int and design[k] == v for k, v in limits.items()),
                 "Opus design limits changed")
        _require(all(self._slots[key] == dict(batch_id=batch, slot=i, model=model, attempt=1,
                     budget_microusd=cap, harness_commit=STUDIES[name]["source"], mode="live",
                     price_microusd=0, scenario_id=f"{prefix}w1d{depth}-s{i+1}") for i, key in enumerate(ordered)),
                 "Opus native slots changed")
        manifest = design["manifest_sha256"]
        _require(ranked.digest(ordered) == self._arms[model]["assignment_digest"], "Opus assignment order changed")
        if name in OPUS_ROUTING:
            _require(requests == sorted(requests)
                     and ranked.digest([card, name, manifest, ordered, requests]) == design["opening_sha256"],
                     "Opus workflow opening changed")
        else:
            _require(ranked.digest([card, requests]) == manifest
                     and ordered == [ranked.digest([manifest, h]) for h in requests],
                     "Opus question or assignment changed")
        _require(list(self.plan()) == list(opus_plan(name)), "Opus public receipt differs from installed plan")

    def check_claim(self, assignment, claim):
        """Reconstruct the wire independently. The DB must still bind slot, lease and receipt chain."""
        model, i = self._positions[assignment]
        history = claim["assistant_history"]
        turns = self._cases[i]["turns"]
        _require(type(history) is list and len(history) < len(turns), "invalid sales turn")
        messages = [] if self._study == CONFIRM else [dict(role="system", content=self._system)]
        for index, turn in enumerate(turns):
            messages.append(dict(role="user", content=turn["user"]))
            if index == len(history):
                break
            text = history[index]
            _require(type(text) is str and _continues(turn, text), "invalid sales continuation")
            messages.append(dict(role="assistant", content=text))
        if self._study in OPUS_COMPARISONS:
            _require(approved_opus_batch(self._slots[assignment]["batch_id"], model), "unapproved Opus batch")
        body = _body(self._arms[model], messages, turn, index, study=self._study)
        prefix = vault._evaluation_request_binding(messages, index)
        expected = dict(
            model=model,
            purpose=vault.EVALUATION_PURPOSE,
            namespace=vault.EVALUATION_NAMESPACE,
            request=f"eval-{index}",
            route=body["provider"]["only"][0],
            limits=body["provider"]["max_price"],
            tokens=body["max_tokens"],
            wire_bytes=len(ranked.wire_bytes(body)),
            request_hash=ranked.digest(body),
            response_schema_sha256="sha256:" + ranked.digest(body.get("response_format")),
            initial_messages_sha256="sha256:" + ranked.digest(messages[:2]),
            **prefix,
            **({} if body["provider"]["zdr"] else {"zero_retention": False}),
        )
        _require(
            not (set(claim) - set(expected))
            & {"previous_transcript_prefix_sha256", "previous_assistant_content_sha256", "research_responses",
               "zero_retention"}
            and ranked.digest({k: claim.get(k) for k in expected}) == ranked.digest(expected),
            "sales claim differs from registered wire",
        )
        return self._slots[assignment].copy()

    def settled_next(self, assignment, *, job, wave, exchanges, identity, usage):
        """Require one fully reconciled native POST per journal entry, including before turn zero."""
        self.check_slot(assignment, job)
        total = sum(row["cost_microusd"] for row in exchanges)
        expected = {"openrouter": {"used": len(exchanges), "inflight": 0}} if exchanges else {}
        _require(
            type(usage["settled_microusd"]) is int
            and usage["settled_microusd"] == total
            and 0 <= total <= job["budget_microusd"]
            and usage["reserved_or_uncertain_microusd"] == usage["inflight_calls"] == 0
            and usage["providers"] == expected,
            "sales usage differs from journal",
        )
        return self.next_body(assignment, wave=wave, job=job, exchanges=exchanges, identity=identity)

    def offer(self, raw):
        from lab_arena.collection_scorecard import load_for

        bid = "pool-" + ranked.digest(raw)
        manifest = self._manifests_by_batch.get(bid)
        if manifest is None:
            raise ValueError("unregistered sales offer")
        if self._study in OPUS_COMPARISONS:
            _require(approved_opus_batch(bid, ranked.OPUS_56), "unapproved Opus batch")
        return load_for(raw, manifest, bid)


SCHEMA = "sales-1000-dev1"


def _pins(study):
    return STUDIES[study]["templates"], STUDIES[study]["design"]


def arm_of(batches):
    """The later arm (its model) or matched study (its name) that owns these batches, or None for the six
    matched models. Never mix them."""
    from lab_arena.collection_sales_index import LATER_ARMS

    batches = set(batches)
    study = [name for name, pins in STUDIES.items() if batches & pins["batches"].keys()]
    if study:
        _require(batches <= STUDIES[study[0]]["batches"].keys(), "check each later sales study separately")
        return study[0]
    owners = [model for model, pins in LATER_ARMS.items() if batches & pins.keys()]
    _require(not owners or batches <= LATER_ARMS[owners[0]].keys(), "check each later sales arm separately")
    return owners[0] if owners else None


def _arm_folder(inputs, model):
    from pathlib import Path

    if model in STUDIES:
        return Path(inputs) / model
    return Path(inputs) / f"{SCHEMA}-{model.split('/')[1]}{ATTEMPTS.get(model, '')}"


def installed(inputs, arm=None):
    from pathlib import Path
    from scripts.collection_review import read_file

    if arm is not None:
        root = _arm_folder(inputs, arm)
        _require(not root.is_symlink(), "invalid sales arm path")
        study = SalesWorkflows(
            read_file(root / "templates.json", maximum=(32 if arm in STUDIES else 4) << 20),
            read_file(root / "design.json", maximum=64 << 10),
        )
        _require(study._binding == (_pins(arm) if arm in STUDIES else ARMS[arm]), "wrong sales arm for path")
        return study
    # Separate immutable bundles. The corrected bundle must be published atomically.
    # Never fall back to an old prompt if a new bundle is incomplete or corrupt.
    updated = Path(inputs) / (SCHEMA + "-category")
    if updated.is_symlink():
        raise ValueError("invalid sales continuation path")
    root = updated if updated.exists() else Path(inputs) / SCHEMA
    study = SalesWorkflows(
        read_file(root / "templates.json", maximum=4 << 20), read_file(root / "design.json", maximum=64 << 10)
    )
    expected = CORRECTED if root == updated else (TEMPLATES, DESIGN)
    _require(study._binding == expected, "wrong sales version for path")
    return study


def gateway_claim(document):
    """Only consult the optional, pinned private study on its own exact opening message."""
    from scripts.collection_evaluation_readiness import INPUTS

    model = document["model"]
    # One model can be in Sales 1000 and in later studies. Its exact opening message names the one it belongs to.
    for arm in (model if model in ARMS else None, *(name for name in STUDIES if model in STUDIES[name]["models"])):
        if not (INPUTS / SCHEMA if arm is None else _arm_folder(INPUTS, arm)).is_dir():
            continue
        study = _gateway_study(INPUTS, arm)
        assignment = study.openings.get((model, document.get("initial_messages_sha256")))
        if assignment is not None:
            return study.check_claim(assignment, document)
    return None


@lru_cache(maxsize=1 + len(ARMS) + len(STUDIES))
def _gateway_study(inputs, arm=None):
    return installed(inputs, arm)
