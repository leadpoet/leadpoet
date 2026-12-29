"""Prospective registration for a separately reviewed Finney 71 Muse round.

The entry signature and the source authority's signed snapshot precede the
technical offer. The resulting protocol is the one used to seal the adapter.
Neither this module nor the separate zero-emission GPU lease allocates rewards.
"""
import re
import time

from lab_arena.signing import public_key_hash, verify_document_signature

from . import custody, sponsor
from .screen import BASE, canonical, digest, fields, require

SCHEMA = "sn71.glimmer.registration.v1"
OPENING_HASH = "glimmer_registration_hash"
# A reviewed deployment must pin the independent source authority. Never read
# an applicant-supplied key, local status file, or environment override.
SOURCE_PUBLIC_KEY_DER = None


def commitment(round_id, hotkey, adapter, recipe):
    """Commit to the private candidate before the technical protocol exists."""
    return canonical([SCHEMA, BASE, round_id, hotkey, digest(adapter), digest(recipe)])


def consent_message(terms):
    fields(terms, "round_id release_sha256 previous parent reference hotkey owner uid commitment")
    require(type(terms["round_id"]) is str and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", terms["round_id"]),
            "invalid Muse round")
    for name in ("release_sha256", "previous", "parent", "reference", "commitment"):
        require(digest(terms[name]) != "0" * 64, "empty registration commitment")
    for name in ("hotkey", "owner"):
        sponsor.check_hotkey(terms[name])
    require(type(terms["uid"]) is int and 0 < terms["uid"] < 65536, "invalid miner UID")
    return (SCHEMA + "/finney/71/" + canonical([BASE, terms])).encode("ascii")


def consent(wallet, terms):
    message = consent_message(terms)
    require(wallet.ss58_address == terms["hotkey"], "incorrect miner wallet")
    return dict(terms=dict(terms), consent=wallet.sign(message).hex())


def protocol(opening):
    """A binding only. Use verify_opening for admission and historical replay."""
    return canonical([SCHEMA, "technical-offers", opening])


def check_membership(snapshot, entries):
    """Check identities against an already authenticated snapshot."""
    from lab_arena.chain import MetagraphSnapshot

    fields(snapshot, "netuid block_number block_hash hotkeys coldkeys validator_permit stake")
    graph = MetagraphSnapshot(**snapshot)
    require(graph.netuid == 71 and graph.block_number > 0 and graph.stake is not None and graph.hotkeys, "wrong source network")
    seen = {graph.hotkeys[0], graph.coldkeys[0]}
    for row in entries:
        t = row["terms"]
        uid = t["uid"]
        require(uid < len(graph.hotkeys) and graph.hotkeys[uid] == t["hotkey"]
                and graph.coldkeys[uid] == t["owner"] and graph.validator_permit[uid] is False,
                "wrong owner, registration or validator permit")
        pair = {t["hotkey"], t["owner"]}
        require(seen.isdisjoint(pair), "overlapping ownership")
        seen.update(pair)


def verify_opening(opening, *, release_sha256, fresh=False):
    """Verify a pinned enrollment against separately reviewed release terms."""
    der = SOURCE_PUBLIC_KEY_DER
    require(bool(der), "Muse source authority not configured")
    key_hash = public_key_hash(der)
    custody.check_pin(dict(der=der.hex(), hash=key_hash))
    fields(opening, "schema issued snapshot entries registrations signature " + OPENING_HASH)
    fields(opening["signature"], "algorithm public_key_hash signature_b64")
    verify_document_signature(opening, hash_field=OPENING_HASH, public_key_der=der,
                              expected_public_key_hash=key_hash)
    _validate(opening, release_sha256, fresh=fresh)
    return protocol(opening)


def _validate(opening, release_sha256, *, fresh):
    from lab_arena import glimmer_program
    from lab_arena.chain import wallet_signature_verifier

    now = time.time()
    issued = opening["issued"]
    require(opening["schema"] == SCHEMA and type(issued) is int and 0 < issued <= now
            and (not fresh or now < issued + custody.FRESH_SECONDS), "wrong or inactive registration")
    entries = opening["entries"]
    require(type(entries) is list and 1 <= len(entries) <= sponsor.MAX_ENTRIES, "invalid roster")
    require(type(opening["registrations"]) is list, "missing gateway registrations")
    for row, accepted in zip(entries, opening["registrations"], strict=True):
        fields(row, "terms consent")
        t = row["terms"]
        message = consent_message(t)
        require(t["release_sha256"] == digest(release_sha256)
                and all(t[k] == entries[0]["terms"][k] for k in ("round_id", "previous", "parent", "reference")),
                "wrong release or predecessor")
        require(type(row["consent"]) is str and re.fullmatch("[0-9a-f]{128}", row["consent"])
                and wallet_signature_verifier(t["hotkey"], row["consent"], message.decode("ascii")),
                "invalid enrollment signature")
        glimmer_program.verify_receipt(accepted, t)
        require(accepted["approval_sha256"] == canonical(t), "different approved terms")
        height = opening["snapshot"]["block_number"]
        require(accepted["accepted_at"] <= issued and (accepted["block"] < height or
                (accepted["block"] == height and accepted["block_hash"] == opening["snapshot"]["block_hash"])),
                "opening predates commitment")
    check_membership(opening["snapshot"], entries)
    require(issued >= glimmer_program.RELEASE["closes"] and
            [v["terms"]["uid"] for v in entries] == sorted(v["terms"]["uid"] for v in entries),
            "round not closed or registration order differs")
