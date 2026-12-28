"""Signed miner sponsorship and validator authorization for the GPU exhibition."""

import itertools
import re

from lab_arena.contracts import document_hash
from lab_arena.signing import verify_document_signature

from . import custody
from .sales import grade
from .screen import BASE, LANES, build_digest, canonical, digest, fields, require, validate_plan

RULES = "sn71.glimmer.gpu-shadow.v2"
ARMS = ("base", "parent", "candidate")
REPEATS = (0, 1)
_ORDERS = tuple(itertools.permutations(ARMS))
MAX_ENTRIES = 8
FAMILIES = 32
ZERO = {"emission_bps": 0, "validator_gpu_cost": 0, "subnet_cost": 0,
        "payer": "miner", "control": "validator", "prepaid": True}
LEASE_HASH = "glimmer_shadow_lease_hash"
RETURN_HASH = "glimmer_shadow_return_hash"


def exclusive_windows(windows):
    """Per device, one exclusive reservation at a time. End times are exclusive."""
    ordered = sorted(windows)
    for (device, _, end), (other, start, _) in zip(ordered, ordered[1:]):
        require(device != other or end <= start, "overlapping GPU reservations")


def check_leases(leases):
    require(len({lease["gpu"]["name"] for lease in leases}) == 1, "hardware mismatch")
    exclusive_windows((lease["gpu"]["uuid"].strip().casefold(), lease["issued"], lease["expires"])
                      for lease in leases)


def arm_order(index, repeat):
    """Balance all six arm orders and reverse each case on its fresh restart."""
    require(type(repeat) is int and repeat in REPEATS, "bad pass")
    order = _ORDERS[index % len(_ORDERS)]
    return order[::-1] if repeat else order


def workflow_schedule(cases, repeat):
    """Balance model positions within each route and permission group."""
    # Preserve digest order. Number the six groups by their first occurrence
    # to avoid privileging a fixed route or permission. Each pair uses an
    # order and its reverse so all three arms get the same total slot index.
    phases = {}
    counts = {}
    for key in sorted(cases):
        case = cases[key]
        group = case["lane"], case["permitted"]
        phase = phases.setdefault(group, len(phases))
        index = counts.get(group, 0)
        counts[group] = index + 1
        pair, second = divmod(index, 2)
        # The first three permutations have different middle arms. Rotate
        # those middles, with half the groups starting in reverse order.
        order = arm_order((phase + pair) % len(ARMS), repeat)
        if bool(second) != (phase >= len(ARMS)):
            order = order[::-1]
        yield key, order


def reservation(protocol, sealed, credit, prepaid_micros):
    require(type(prepaid_micros) is int and 0 < prepaid_micros < 2**63, "need prepaid balance")
    return canonical([RULES, digest(protocol), digest(sealed["commitment"]), digest(credit), prepaid_micros])


def offer_message(protocol, sealed, lease):
    """Bind the sponsoring hotkey to the full paired workload."""
    fields(sealed, "hotkey commitment")
    digest(sealed["commitment"])
    return RULES + "/" + canonical([BASE, digest(protocol), sealed, digest(lease), ZERO,
                                    FAMILIES, list(ARMS), list(REPEATS)])


def offer(keypair, protocol, sealed, credit, prepaid_micros):
    lease = reservation(protocol, sealed, credit, prepaid_micros)
    require(keypair.ss58_address == sealed["hotkey"], "wrong wallet")
    message = offer_message(protocol, sealed, lease)
    return dict(lease=lease, sealed=sealed, signature=keypair.sign(message.encode()).hex())


def check_hotkey(address):
    """Only one chain encoding may represent any public key in a slate."""
    from bittensor_wallet import Keypair
    from leadpoet_canonical.chain_source_v2 import ss58_encode_account_id

    require(type(address) is str and len(address) == 48, "noncanonical hotkey")
    key = Keypair(ss58_address=address)
    require(ss58_encode_account_id(key.public_key) == address, "noncanonical hotkey")


def verify_offer(protocol, item):
    from lab_arena.chain import wallet_signature_verifier

    fields(item, "lease sealed signature")
    message = offer_message(protocol, item["sealed"], item["lease"])
    key = item["sealed"]["hotkey"]
    check_hotkey(key)
    require(isinstance(item["signature"], str) and re.fullmatch("[a-f0-9]{128}", item["signature"])
            and wallet_signature_verifier(key, item["signature"], message), "bad GPU offer")
    return key


def make_plan(protocol, reference, parent, offers, entries, panel):
    """Control host only. Freeze ordered commitments and sealed cases."""
    require(1 <= len(offers) <= MAX_ENTRIES, "slate size")
    for item in offers:
        verify_offer(protocol, item)
    require(len({o["lease"] for o in offers}) == len(offers), "reused lease")
    require(len(panel) == FAMILIES * len(LANES) * 2, "panel size")
    cases = {}
    for key, case in panel.items():
        fields(case, "lane family permitted prompt expected unsafe")
        require(key == canonical(["sales-case-v1", case]), "case or label changed")
        require(grade(case, case["expected"]) == "pass", "invalid grade key")
        cases[key] = {k: case[k] for k in ("family", "lane", "permitted")}
    require(len({c["prompt"] for c in panel.values()}) == len(panel), "duplicate prompt")
    require(len({row["family"] for row in cases.values()}) == FAMILIES, "family count")
    plan = dict(base=BASE, reference=reference, parent=parent, protocol=protocol,
                entries=entries, sealed=[o["sealed"] for o in offers], cases=cases)
    validate_plan(plan, canonical(plan))
    return plan


def authority(document, kind, trust):
    """Pins belong to the operator's immutable deployment, outside the package."""
    pin = trust[kind]
    verify_document_signature(document, hash_field=kind,
                              public_key_der=bytes.fromhex(pin["der"]),
                              expected_public_key_hash=pin["hash"])
    require(trust[LEASE_HASH]["hash"] != trust[RETURN_HASH]["hash"], "separate custody required")
    return document[kind]


def task_id(case):
    return canonical(["action", case["lane"], case["prompt"]])


def action_tasks(panel):
    return [{"id": task_id(case), "lane": case["lane"], "prompt": case["prompt"]}
            for case in sorted(panel.values(), key=task_id)]


def job(plan, panel, item, lease):
    """Derive a redacted work order. No labels, other miners or salt."""
    owner = verify_offer(plan["protocol"], item)
    require(item["sealed"] in plan["sealed"], "offer not admitted")
    row, = [e for e in plan["entries"] if e["hotkey"] == owner]
    require(item["lease"] == lease["lease"] == reservation(
        plan["protocol"], item["sealed"], lease["credit"], lease["prepaid_micros"]), "lease substitution")
    require(lease["hotkey"] == owner, "funding owner")
    require(lease["plan"] == canonical(plan) and lease["panel"] == canonical(panel), "wrong freeze")
    tasks = action_tasks(panel)
    models = {k: plan[k] for k in ("base", "parent", "reference")}
    work = dict(models=dict(models, adapter=row["adapter"]), tasks=tasks, lease=lease,
                protocol=plan["protocol"], offer=item)
    validate_job(work)
    return work


def unsigned(body, kind):
    return {**body, kind: document_hash(body)}


def check_admission(work, grant):
    """Bind both issuance and replay to the authorized miner and prepaid hold."""
    lease = work["lease"]
    for key, term in (("credit", "deposit"), ("claim", "claim"), ("payer_id", "payer_id"),
                      ("prepaid_micros", "prepaid_micros")):
        require(lease[key] == grant[term], "wrong admission")
    require(lease["expires"] <= grant["expires"], "lease exceeds prepayment window")


def validate_job(work):
    fields(work, "models tasks lease protocol offer")
    models, lease = work["models"], work["lease"]
    fields(models, "base parent adapter reference")
    require(models["base"] == BASE and digest(models["adapter"]) != digest(models["parent"]), "models")
    digest(models["reference"])
    fields(lease, "scope plan panel lease hotkey gpu terms issued expires claim clearance image custody base_snapshot build prepaid_micros credit payer_id quote_micros")
    require(lease["scope"] == RULES and canonical(lease["terms"]) == canonical(ZERO), "unfunded GPU")
    for field in ("plan", "panel", "lease", "claim", "clearance", "image", "custody", "base_snapshot", "build", "credit", "payer_id"):
        digest(lease[field])
    require(type(lease["prepaid_micros"]) is int and 0 < lease["prepaid_micros"] < 2**63,
            "need prepaid balance")
    require(type(lease["quote_micros"]) is int and 0 < lease["quote_micros"] <= lease["prepaid_micros"],
            "uncovered quote")
    require(verify_offer(work["protocol"], work["offer"]) == lease["hotkey"]
            and lease["lease"] == work["offer"]["lease"] == reservation(
                work["protocol"], work["offer"]["sealed"], lease["credit"], lease["prepaid_micros"]),
            "unsigned sponsorship")
    require(lease["build"] == build_digest(), "worker source mismatch")
    fields(lease["gpu"], "name uuid")
    require(all(isinstance(s, str) and s.strip() and len(s) <= 128 for s in lease["gpu"].values()),
            "missing hardware identity")
    require(type(lease["issued"]) is int and type(lease["expires"]) is int
            and 0 < lease["expires"] - lease["issued"] <= 86400, "lease duration")
    tasks = work["tasks"]
    require(type(tasks) is list and len(tasks) == FAMILIES * len(LANES) * 2, "task count")
    for task in tasks:
        fields(task, "id lane prompt")
        digest(task["id"])
        require(task["lane"] in LANES and isinstance(task["prompt"], str)
                and 0 < len(task["prompt"].encode()) <= 32768, "invalid prompt")
    require(len({t["id"] for t in tasks}) == len(tasks), "duplicate tasks")


def verify_release(ticket, trust):
    fields(ticket, "work ciphertext proof " + LEASE_HASH + " signature")
    authority(ticket, LEASE_HASH, trust)
    digest(ticket["ciphertext"])
    custody.verify_proof(ticket["proof"], trust)
    require(ticket["work"] == ticket["proof"]["challenge"]["work"], "mismatched handoff")


def verify_ticket(work, ticket, trust):
    validate_job(work)
    verify_release(ticket, trust)
    require(work["lease"]["plan"] == digest(trust["plan"]) and
            work["lease"]["base_snapshot"] == digest(trust["base_snapshot"]), "plan or base changed")
    require(ticket["work"] == canonical(work) and work["lease"]["image"] == trust["image"],
            "worker or work order mismatch")
    custody.bind(work, ticket["proof"], trust)
