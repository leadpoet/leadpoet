"""One measured process per lease. No wallet, cloud credential or persistent key."""
import base64
from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
from pathlib import Path
import select
import sys
import time

from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec, rsa

from lab_arena.signing import ArenaSigner, sign_document

from . import custody, envelope
from .benchmark import supervised_run, write
from .screen import canonical, fields, read, require
from .sponsor import REPEATS, verify_release, verify_ticket


def protect_supervisor():
    """Require a locked-down Linux service before any session keys exist."""
    import ctypes

    require(sys.platform == "linux" and os.geteuid() != 0, "unprivileged Linux service required")
    status = dict(row.split(":", 1) for row in Path("/proc/self/status").read_text().splitlines()
                  if ":" in row)
    require(status["NoNewPrivs"].strip() == "1" and
            all(int(status[k], 16) == 0 for k in ("CapEff", "CapPrm", "CapInh", "CapAmb")),
            "disable privilege escalation and drop capabilities")
    # PR_SET_DUMPABLE and PR_GET_DUMPABLE. Keep the private keys out of core
    # dumps and deny same-UID tracing of this process by a spawned worker.
    prctl = ctypes.CDLL(None).prctl
    require(prctl(4, 0, 0, 0, 0) == 0 and prctl(3, 0, 0, 0, 0) == 0, "supervisor isolation failed")


def local_gpu():
    import torch
    from .runtime import gpu_identity
    return gpu_identity(torch)


class Session(ArenaSigner):
    """Fresh identities for this supervisor only. Never passed to the GPU children."""

    def __init__(self, challenge):
        self._signing = ec.generate_private_key(ec.SECP256R1())
        self.public_key_der = self._signing.public_key().public_bytes(
            serialization.Encoding.DER, serialization.PublicFormat.SubjectPublicKeyInfo)
        self._recipient = rsa.generate_private_key(public_exponent=65537, key_size=3072)
        now = datetime.now(timezone.utc)
        name = x509.Name([x509.NameAttribute(x509.NameOID.COMMON_NAME, "SN71 one-use recipient")])
        cert = (x509.CertificateBuilder().subject_name(name).issuer_name(name)
                .public_key(self._recipient.public_key()).serial_number(x509.random_serial_number())
                .not_valid_before(now - timedelta(minutes=1))
                .not_valid_after(now + timedelta(seconds=custody.FRESH_SECONDS))
                .sign(self._recipient, hashes.SHA256()))
        self.hello = dict(challenge=challenge, recipient=cert.public_bytes(serialization.Encoding.DER).hex(),
                          session=dict(der=self.public_key_der.hex(), hash=self.public_key_hash))

    def sign(self, message):
        return self._signing.sign(message, ec.ECDSA(hashes.SHA256()))

    def execute(self, payload, trust, assets, spool):
        fields(payload, "ticket ciphertext")
        ticket = payload["ticket"]
        # Validate both signatures, recipient and ciphertext BEFORE decryption.
        verify_release(ticket, trust)
        proof = ticket["proof"]
        custody.fresh(proof, time.time())
        require(all(proof[k] == v for k, v in self.hello.items()), "different supervisor")
        blob = base64.b64decode(payload["ciphertext"], validate=True)
        require(hashlib.sha256(blob).hexdigest() == ticket["ciphertext"], "ciphertext mismatch")
        require(local_gpu() == proof["challenge"]["target"]["gpu"], "different local GPU")
        if "public_practice_models" in trust:
            require(canonical(custody.public_mount(assets, trust)) == proof["evidence"]["public_artifacts"],
                    "different public practice mount")
        custody.fresh(proof, time.time())
        key, self._recipient = self._recipient, None
        work = envelope.unseal(blob, proof["recipient"], key)
        del key
        verify_ticket(work, ticket, trust)
        folder = spool / work["lease"]["lease"]
        require(not folder.exists(), "previous attempt")
        try:
            for repeat in REPEATS:
                supervised_run(work, ticket, trust, assets, spool, repeat)
        finally:
            if (folder / "0/start.json").is_file():
                request = custody.capture_request(folder, ticket)
                receipt = sign_document(self, request, hash_field=custody.CAPTURE_HASH)
                write(folder / "capture.json", receipt)


def packet(folder, trust):
    """The only outbound job contains a ticket and sealed data."""
    ticket = read(folder / "ticket.json")
    work = read(folder / "work.json")
    verify_ticket(work, ticket, trust)
    custody.fresh(ticket["proof"], time.time())
    custody.check_evidence(folder, ticket["proof"])
    require(time.time() < work["lease"]["expires"], "expired lease")
    blob = (folder / "sealed.der").read_bytes()
    require(hashlib.sha256(blob).hexdigest() == ticket["ciphertext"], "ciphertext mismatch")
    return dict(ticket=ticket, ciphertext=base64.b64encode(blob).decode("ascii"))


def run(challenge, trust, assets, spool):
    """The measured launcher binds the initial public hello to vendor evidence."""
    protect_supervisor()
    custody.check_target(challenge, trust)
    remaining = min(challenge["issued"] + custody.FRESH_SECONDS, challenge["target"]["expires"]) - time.time()
    require(0 < remaining <= custody.FRESH_SECONDS and challenge["policy"] == trust["policy"],
            "invalid worker challenge")
    stop = time.monotonic() + remaining
    session = Session(challenge)
    print(json.dumps(session.hello), flush=True)
    fd = sys.stdin.fileno()
    data = bytearray()
    while not data.endswith(b"\n"):
        require(select.select([fd], [], [], max(0, stop - time.monotonic()))[0], "handoff timed out")
        chunk = os.read(fd, 65536)
        require(chunk and len(data) + len(chunk) <= 2 * envelope.MAX_ENVELOPE, "missing or oversized handoff")
        data.extend(chunk)
    session.execute(json.loads(data), trust, assets, spool)
