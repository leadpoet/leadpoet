"""SN71 assignment receipts for the private controller. No uploads or weight changes."""

import time

from gateway.utils.hotkey_roles import validator_uid
from lab_arena.chain import MetagraphSnapshot, uid_for_hotkey, wallet_signature_verifier

from . import custody, sponsor
from .screen import canonical, digest, fields, require

ASSIGNMENT_HASH = "glimmer_validator_assignment_hash"
SCOPE = "sn71.glimmer.validator-assignment.v1"
VECTORS = ("hotkeys", "coldkeys", "validator_permit", "stake")


def _message(body):
    return SCOPE + "/" + canonical(body)


def _snapshot(data, validator):
    fields(data, "netuid block_number block_hash " + " ".join(VECTORS))
    require(all(type(data[k]) is list for k in VECTORS)
            and all(type(x) in (int, float) for x in data["stake"]), "invalid role vectors")
    snapshot = MetagraphSnapshot(**data)
    require(snapshot.block_number > 0, "missing finalized block")
    sponsor.check_hotkey(validator)
    uid = validator_uid(snapshot, validator, netuid=71, network_name="finney")
    return snapshot, uid


def accept(hotkey, stage, head):
    """The validator sees the stage and commitment only, keeping their wallet local."""
    require(stage in ("discovery", "confirmation"), "invalid assignment stage")
    body = dict(network="finney", stage=stage, head=digest(head), validator=hotkey.ss58_address,
                issued=int(time.time()))
    return dict(body, acceptance=hotkey.sign(_message(body).encode()).hex())


def _validate_acceptance(document):
    issued = document["issued"]
    require(type(issued) is int and issued <= time.time() < issued + custody.FRESH_SECONDS,
            "stale or future assignment")
    body = {k: document[k] for k in ("network", "stage", "head", "validator", "issued")}
    require(wallet_signature_verifier(document["validator"], document["acceptance"], _message(body)),
            "invalid validator acceptance")


def _observe(chain):
    require(chain.config.network_name == "finney" and chain.config.netuid == 71, "wrong chain")
    snapshot = chain.metagraph(finalized=True, refresh=True)
    data = {k: list(getattr(snapshot, k)) for k in VECTORS}
    data.update(netuid=snapshot.netuid, block_number=snapshot.block_number, block_hash=snapshot.block_hash)
    return data


def request(chain, acceptance):
    """Issuer host. Fetch its own finalized snapshot through the trusted ArenaChain."""
    fields(acceptance, "network stage head validator issued acceptance")
    require(acceptance["network"] == "finney", "wrong chain")
    require(acceptance["stage"] in ("discovery", "confirmation") and digest(acceptance["head"]),
            "invalid assignment")
    _validate_acceptance(acceptance)
    data = _observe(chain)
    _snapshot(data, acceptance["validator"])
    return sponsor.unsigned(dict(acceptance, snapshot=data), ASSIGNMENT_HASH)


def verify(document, trust, stage, head, offers, *, prior_owners=None):
    """Enforce the assigned validator, registered cohort and separation on the controller."""
    fields(document, "network stage head validator issued snapshot acceptance " + ASSIGNMENT_HASH + " signature")
    sponsor.authority(document, ASSIGNMENT_HASH, {**trust, ASSIGNMENT_HASH: trust[sponsor.LEASE_HASH]})
    require(document["network"] == "finney" and document["head"] == head
            and document["stage"] == stage, "wrong assignment")
    _validate_acceptance(document)
    validator = document["validator"]
    snapshot, uid = _snapshot(document["snapshot"], validator)
    owner = snapshot.coldkeys[uid]
    sponsor.check_hotkey(owner)
    owners = {}
    miner_identities = set()
    assigned = {validator, owner}
    if prior_owners is not None:
        require(assigned.isdisjoint(prior_owners) and assigned.isdisjoint(prior_owners.values()),
                "prior miner conflict")
    for offer in offers:
        key = offer["sealed"]["hotkey"]
        miner = uid_for_hotkey(snapshot, key)
        require(miner is not None, "unregistered miner")
        sponsor.check_hotkey(snapshot.coldkeys[miner])
        require(snapshot.coldkeys[miner] not in owners.values(), "duplicate miner owner")
        owners[key] = snapshot.coldkeys[miner]
        identities = {key, owners[key]}
        require(identities.isdisjoint(miner_identities), "overlapping miner identities")
        miner_identities.update(identities)
        require(assigned.isdisjoint((key, owners[key])), "validator cannot score own miner")
        if prior_owners is not None:
            require(prior_owners.get(key) == owners[key], "miner ownership changed")
    return dict(validator=validator, validator_owner=owner, owners=owners, issued=document["issued"],
                block=snapshot.block_number, block_hash=snapshot.block_hash,
                receipt=document[ASSIGNMENT_HASH])


def launch(chain, assigned, *, worker=None):
    """Custodian host. Recheck current eligibility before handing over any work."""
    receipt = dict(validator=assigned["validator"], assignment=assigned["receipt"],
                   issued=int(time.time()), snapshot=_observe(chain))
    if worker is not None:
        receipt["worker"] = worker
    verify_launch(receipt, assigned)
    return receipt


def verify_launch(receipt, assigned, *, registered=False):
    """Replay the custodian's independent observation at start, even after expiry."""
    extra = " worker" if type(receipt) is dict and "worker" in receipt else ""
    fields(receipt, "validator assignment issued snapshot" + extra + (" registration registered" if registered else ""))
    require(receipt["validator"] == assigned["validator"] and receipt["assignment"] == assigned["receipt"],
            "wrong launch assignment")
    require(type(receipt["issued"]) is int and assigned["issued"] <= receipt["issued"] <= time.time(),
            "invalid launch time")
    if registered:
        digest(receipt["registration"])
        require(type(receipt["registered"]) is int and receipt["issued"] <= receipt["registered"] <= time.time()
                and receipt["registered"] < receipt["issued"] + custody.FRESH_SECONDS, "invalid registration")
    snapshot, uid = _snapshot(receipt["snapshot"], assigned["validator"])
    require(snapshot.block_number > assigned["block"] or
            (snapshot.block_number == assigned["block"] and snapshot.block_hash == assigned["block_hash"]),
            "inconsistent finalized head")
    require(snapshot.coldkeys[uid] == assigned["validator_owner"], "validator ownership changed")
    for hotkey, owner in assigned["owners"].items():
        miner = uid_for_hotkey(snapshot, hotkey)
        require(miner is not None and snapshot.coldkeys[miner] == owner, "miner ownership changed")


def fresh_launch(launch, started):
    require(launch.get("registered", launch["issued"]) <= started < launch["issued"] + custody.FRESH_SECONDS,
            "stale launch")


def check_start(launch, started, commitment):
    require(commitment == canonical(launch), "wrong launch commitment")
    fresh_launch(launch, started)


def probe_launch(launch):
    """Give the supervisor only a commitment and the original freshness clock."""
    return dict(issued=launch["issued"], commitment=canonical(launch))


def _completion(launch, reservation, teardown, captures):
    require(type(captures) is list and len(captures) in (1, 2), "missing execution receipts")
    return "sn71.glimmer.validator-completion.v1/" + canonical(
        [canonical(launch), reservation, digest(teardown), captures])


def acknowledge(hotkey, launch, reservation, teardown, captures):
    """The assigned validator checks the originals and signs on the separate wallet host."""
    require(hotkey.ss58_address == launch["validator"], "different validator")
    return hotkey.sign(_completion(launch, reservation, teardown, captures).encode()).hex()


def verify_completion(release, captures):
    launch = release["launch"]
    message = _completion(launch, release["reservation"], release["teardown"], captures)
    require(wallet_signature_verifier(launch["validator"], release["acknowledgement"], message),
            "missing validator acknowledgement")
