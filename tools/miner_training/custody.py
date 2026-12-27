"""Verify a measured supervisor's handoff and bind the private archive to its key.

The independently pinned verifier, not the miner or this file, evaluates vendor
quotes, the measured launcher, billing records and the native funded claim.
"""
import hashlib
import secrets
import time

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ec

from lab_arena.signing import public_key_hash, verify_document_signature

from .screen import canonical, digest, fields, read, require

PROOF_HASH = "glimmer_shadow_custody_hash"
CAPTURE_HASH = "glimmer_shadow_capture_hash"
FRESH_SECONDS = 600
_COMMON = ("measured_supervisor", "isolated_inference", "validator_exclusive",
           "miner_prepaid_cap", "native_claim")
CHECKS = ("cpu_tee", "gpu_confidential", "protected_link", *_COMMON)
PRACTICE_CHECKS = ("dedicated_host", "allocated_gpu", "public_artifacts", *_COMMON)


def check_public_practice(work, trust):
    """A pinned, non-secret exercise only. Neither miner nor host can select this policy."""
    if "public_practice_models" not in trust:
        return
    from . import sales, sponsor

    panel = sales.cases(sales.PUBLIC_SEED, sponsor.FAMILIES)
    require(digest(trust["public_practice_models"]) == canonical(work["models"])
            and work["lease"]["panel"] == canonical(panel)
            and work["tasks"] == sponsor.action_tasks(panel), "unapproved public practice work")


def public_mount(root, trust):
    """Inventory a separately staged single-miner mount before transfer and on receipt."""
    from . import adapter, replay
    from .screen import BASE

    def directory(path, names):
        require(path.is_dir() and not path.is_symlink() and {p.name for p in path.iterdir()} == set(names),
                "unexpected public mount contents")

    pin = digest(trust["public_practice_models"])
    directory(root, ("snapshots", "candidate", "parent", "reference"))
    snapshots = root / "snapshots"
    directory(snapshots, (replay.REVISION,))
    base, _ = replay.inventory(snapshots / replay.REVISION)
    require(canonical(base) == digest(trust["base_snapshot"]), "unapproved public snapshot")
    artifacts, models = {}, {"base": BASE}
    for name in ("reference", "parent", "candidate"):
        directory(root / name, (adapter.ADAPTER_FILENAME,))
        data = adapter.read_regular_file(root / name / adapter.ADAPTER_FILENAME)
        artifacts[name] = hashlib.sha256(data).hexdigest()
        if name == "reference":
            reference = data
            models[name] = artifacts[name]
        else:
            models["adapter" if name == "candidate" else name] = adapter.validate_adapter_bytes(data, reference).sha256
    require(canonical(models) == pin, "unapproved public practice artifacts")
    return dict(base_snapshot=trust["base_snapshot"], models=pin, artifacts=artifacts)


def check_pin(pin):
    fields(pin, "der hash")
    der = bytes.fromhex(pin["der"])
    key = serialization.load_der_public_key(der)
    require(isinstance(key, ec.EllipticCurvePublicKey) and isinstance(key.curve, ec.SECP256R1)
            and key.public_bytes(serialization.Encoding.DER, serialization.PublicFormat.SubjectPublicKeyInfo) == der
            and public_key_hash(der) == pin["hash"], "invalid deployment key")
    return der


def target(lease):
    return {k: lease[k] for k in ("plan", "image", "base_snapshot", "build", "gpu", "expires")}


def check_target(item, trust):
    from .sponsor import build_digest

    fields(item, "nonce issued work lease policy target")
    for key in ("nonce", "work", "lease", "policy"):
        digest(item[key])
    require(item["policy"] == digest(trust["policy"]), "wrong custody policy")
    requested = item["target"]
    fields(requested, "plan image base_snapshot build gpu expires")
    require(all(requested[k] == digest(trust[k]) for k in ("plan", "image", "base_snapshot"))
            and requested["build"] == build_digest(), "untrusted handoff target")
    require(type(item["issued"]) is int and type(requested["expires"]) is int and
            0 < requested["expires"] - item["issued"] <= 86400, "invalid handoff window")


def challenge(work, trust):
    check_public_practice(work, trust)
    now = int(time.time())
    lease = work["lease"]
    require(lease["issued"] <= now < lease["expires"], "lease not active")
    return dict(nonce=secrets.token_hex(32), issued=now, work=canonical(work),
                lease=canonical(lease), policy=digest(trust["policy"]), target=target(lease))


def verify_proof(proof, trust):
    from .envelope import validate_recipient
    from .sponsor import LEASE_HASH, RETURN_HASH, authority

    # Standalone practice has no assignment. Require the champion's binding before issuance.
    require("champion" not in trust or "probe_launch" in proof, "missing probe launch")
    extra = "probe_launch " if "probe_launch" in proof else ""
    fields(proof, "challenge verified evidence recipient session " + extra + PROOF_HASH + " signature")
    if extra:
        launch = proof["probe_launch"]
        fields(launch, "issued commitment")
        digest(launch["commitment"])
        require(type(launch["issued"]) is int and type(proof["verified"]) is int
                and 0 < launch["issued"] <= proof["verified"] < launch["issued"] + FRESH_SECONDS,
                "invalid probe launch")
    authority(proof, PROOF_HASH, trust)
    item = proof["challenge"]
    check_target(item, trust)
    require(type(item["issued"]) is int and type(proof["verified"]) is int and
            0 < item["issued"] <= proof["verified"] < item["issued"] + FRESH_SECONDS,
            "invalid attestation time")
    checks = PRACTICE_CHECKS if "public_practice_models" in trust else CHECKS
    fields(proof["evidence"], " ".join(checks))
    require(len({digest(v) for v in proof["evidence"].values()}) == len(checks), "reused evidence")
    check_pin(proof["session"])
    require(len({trust[k]["hash"] for k in (LEASE_HASH, RETURN_HASH, PROOF_HASH)}
                | {proof["session"]["hash"]}) == 4, "separate custody required")
    validate_recipient(proof["recipient"])


def check_evidence(folder, proof):
    """Private verifier exports are required on both the issuer and replay hosts."""
    from .adapter import read_regular_file
    names = set(proof["evidence"])
    require(names == set(CHECKS) or names == set(PRACTICE_CHECKS), "invalid proof evidence")
    for name in names:
        data = read_regular_file(folder / "evidence" / name, 16 * 1024 * 1024)
        require(data and hashlib.sha256(data).hexdigest() == proof["evidence"][name],
                "custody evidence mismatch")


def bind(work, proof, trust):
    check_public_practice(work, trust)
    item = proof["challenge"]
    lease = work["lease"]
    require(proof["evidence"]["native_claim"] == lease["claim"], "wrong native claim")
    require(item["work"] == canonical(work) and item["lease"] == canonical(lease)
            and item["target"] == target(lease)
            and lease["issued"] <= item["issued"] <= proof["verified"] < lease["expires"],
            "wrong handoff")


def fresh(proof, now):
    if "probe_launch" in proof:
        issued = proof["probe_launch"]["issued"]
        require(issued <= now < issued + FRESH_SECONDS, "stale launch")
    require(proof["verified"] <= now < min(proof["challenge"]["issued"] + FRESH_SECONDS,
                                           proof["challenge"]["target"]["expires"]),
            "stale or future handoff")


def archive(folder):
    """Cover interrupted as well as completed requests. Never follow links."""
    require(folder.is_dir() and not folder.is_symlink(), "untrusted archive")
    files = {}
    for path in folder.iterdir():
        if path.name == "capture.json":
            continue
        require(path.name in ("0", "1") and path.is_dir() and not path.is_symlink(), "unexpected pass")
        for entry in path.iterdir():
            require(entry.is_file() and not entry.is_symlink() and len(files) < 2400, "unexpected archive")
            with entry.open("rb") as stream:
                files[path.name + "/" + entry.name] = hashlib.file_digest(stream, "sha256").hexdigest()
    require("0/start.json" in files, "no worker attempt")
    return canonical(files)


def capture_request(folder, ticket):
    from .sponsor import LEASE_HASH, unsigned

    return unsigned(dict(ticket=ticket[LEASE_HASH], archive=archive(folder)), CAPTURE_HASH)


def verify_capture(folder, ticket):
    pin = ticket["proof"]["session"]
    path = folder / "capture.json"
    require(not path.is_symlink(), "unexpected capture link")
    record = read(path)
    verify_document_signature(record, hash_field=CAPTURE_HASH, public_key_der=check_pin(pin),
                              expected_public_key_hash=pin["hash"])
    require({k: v for k, v in record.items() if k != "signature"} == capture_request(folder, ticket),
            "altered capture")
    fresh(ticket["proof"], read(folder / "0/start.json")["started"])
    return record[CAPTURE_HASH]
