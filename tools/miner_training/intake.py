"""Prepare a private slate for shadow.freeze without opening a submission service.

Usage: python -m tools.miner_training.intake PRIVATE_ROOT --ledger-sha256 SHA256

The operator supplies the raw SHA-256 of an independently ordered ledger out
of band. PRIVATE_ROOT must be owned by the operator and mode 0700. It contains
ledger.json (protocol, reference, parent, offers), reference/ and parent/
(each with adapter_model.safetensors), and <lease>/reveal.json, recipe.json
and candidate/adapter_model.safetensors. The reference is a raw file hash and
the parent is a canonical tensor fingerprint. Successful preparation creates
slate.json exclusively. Use it with shadow.freeze and revalidate assets with
shadow preflight. This does not establish registration, funding or permission
to run; the independent operator must check those and enforce unique rounds.
"""

import argparse
from contextlib import contextmanager
import hashlib
import json
import os
import stat

from .adapter import ADAPTER_FILENAME, MAX_FILE_BYTES, require_new_update, validate_adapter_bytes
from . import screen

JSON_LIMIT = 1024 * 1024


@contextmanager
def _directory(name, parent=None):
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    fd = os.open(name, flags, dir_fd=parent)
    try:
        yield fd
    finally:
        os.close(fd)


def _read(fd, name, limit):
    # Open only fixed filenames under an already opened directory.
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
    file_fd = os.open(name, flags, dir_fd=fd)
    with os.fdopen(file_fd, "rb") as stream:
        info = os.fstat(stream.fileno())
        screen.require(stat.S_ISREG(info.st_mode) and info.st_nlink == 1 and info.st_size <= limit,
                       "invalid private file")
        data = stream.read(limit + 1)
        screen.require(len(data) <= limit, "private file too large")
        return data


def _json(raw, *, parse_float=float):
    def invalid_constant(_):
        raise ValueError("invalid JSON constant")
    return json.loads(raw, object_pairs_hook=screen._unique, parse_constant=invalid_constant,
                      parse_float=parse_float)


def check_recipe(raw, parent):
    manifest = _json(raw)
    screen.fields(manifest, "base parent trainer_sha256 data_sha256 settings_sha256")
    screen.require(manifest["base"] == screen.BASE and manifest["parent"] == parent, "wrong recipe scope")
    for key in ("trainer_sha256", "data_sha256", "settings_sha256"):
        screen.digest(manifest[key])


def _adapter(fd, name):
    with _directory(name, fd) as directory:
        screen.require(os.listdir(directory) == [ADAPTER_FILENAME], "invalid adapter directory")
        return _read(directory, ADAPTER_FILENAME, MAX_FILE_BYTES)


def _prepare(root, expected_ledger):
    from . import sponsor

    raw = _read(root, "ledger.json", JSON_LIMIT)
    screen.require(hashlib.sha256(raw).hexdigest() == screen.digest(expected_ledger),
                   "ledger digest mismatch")
    ledger = _json(raw)
    screen.fields(ledger, "protocol reference parent offers")
    protocol = screen.digest(ledger["protocol"])
    reference_hash = screen.digest(ledger["reference"])
    parent_hash = screen.digest(ledger["parent"])
    offers = ledger["offers"]
    screen.require(type(offers) is list and 1 <= len(offers) <= sponsor.MAX_ENTRIES, "invalid slate size")

    # Authenticate the complete, independently ordered slate before reading reveals.
    owners = [sponsor.verify_offer(protocol, offer) for offer in offers]
    leases = [screen.digest(offer["lease"]) for offer in offers]
    commits = [offer["sealed"]["commitment"] for offer in offers]
    screen.require(len(set(owners)) == len(set(leases)) == len(set(commits)) == len(offers),
                   "duplicate offer")

    entries = []
    for lease in leases:
        with _directory(lease, root) as directory:
            entries.append(_json(_read(directory, "reveal.json", JSON_LIMIT)))
    screen.reveal(entries, protocol, [offer["sealed"] for offer in offers])
    slate = dict(protocol=protocol, reference=reference_hash, parent=parent_hash,
                 offers=offers, entries=entries)
    _check_assets(root, slate)
    return slate


def check_assets(directory, slate, *, exposed=()):
    """Validate the files again at the point of use, including an imported slate."""
    with _directory(directory) as root:
        _check_assets(root, slate, exposed=exposed)


def _check_assets(root, slate, *, exposed=()):
    from . import sponsor

    offers = slate["offers"]
    screen.require(type(offers) is list and 1 <= len(offers) <= sponsor.MAX_ENTRIES, "invalid slate size")
    reference = _adapter(root, "reference")
    screen.require(hashlib.sha256(reference).hexdigest() == slate["reference"], "reference mismatch")
    parent = _adapter(root, "parent")
    parent_hash = slate["parent"]
    screen.require(validate_adapter_bytes(parent, reference).sha256 == parent_hash, "parent mismatch")
    previous = {}
    for offer, reveal in zip(offers, slate["entries"], strict=True):
        lease = screen.digest(offer["lease"])
        with _directory(lease, root) as directory:
            candidate = _adapter(directory, "candidate")
            screen.require(validate_adapter_bytes(candidate, reference).sha256 == reveal["adapter"],
                           "candidate mismatch")
            recipe = _read(directory, "recipe.json", JSON_LIMIT)
            screen.require(hashlib.sha256(recipe).hexdigest() == reveal["recipe"], "recipe mismatch")
            screen.require(reveal["adapter"] != parent_hash, "parent replay")
            check_recipe(recipe, parent_hash)
        require_new_update(candidate)
        require_new_update(candidate, parent)
        for source, prior_lease, prior_pin in exposed:
            with _directory(source) as archive, _directory(screen.digest(prior_lease), archive) as directory:
                prior = _adapter(directory, "candidate")
            screen.require(validate_adapter_bytes(prior, reference).sha256 == prior_pin, "exposed adapter changed")
            require_new_update(candidate, prior)
            del prior
        # Keep memory bounded by one comparison, even with eight large adapters.
        for earlier, pin in previous.items():
            with _directory(earlier, root) as directory:
                peer = _adapter(directory, "candidate")
            screen.require(hashlib.sha256(peer).digest() == pin, "prior candidate changed")
            require_new_update(candidate, peer)
            del peer
        previous[lease] = hashlib.sha256(candidate).digest()


def prepare(private_root, expected_ledger):
    """Validate and write one exclusive slate. Never accept paths from submissions."""
    with _directory(private_root) as root:
        info = os.fstat(root)
        screen.require(info.st_uid == os.geteuid() and not info.st_mode & 0o077, "root must be private")
        slate = _prepare(root, expected_ledger)
        raw = json.dumps(slate, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
        fd = os.open("slate.json", os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                     0o600, dir_fd=root)
        with os.fdopen(fd, "wb") as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        return hashlib.sha256(raw).hexdigest()


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("private_root")
    cli.add_argument("--ledger-sha256", required=True)
    args = cli.parse_args(argv)
    try:
        result = prepare(args.private_root, args.ledger_sha256)
    except (ValueError, OSError, TypeError, KeyError) as exc:
        cli.exit(1, "Intake stopped (" + type(exc).__name__ + "). Check private inputs.\n")
    print(json.dumps({"slate_sha256": result}))


if __name__ == "__main__":
    main()
