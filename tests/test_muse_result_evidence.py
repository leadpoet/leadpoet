"""Reduced signed workflow fixtures only. No network calls or real awards."""
import json
from contextlib import closing as connection_scope
from copy import deepcopy
from hashlib import sha256

import pytest
from bittensor_wallet import Keypair

from lab_arena import glimmer_program as program
from leadpoet_canonical import muse_rewards
from lab_arena.signing import LocalSigner, sign_document
from scripts import muse_result_evidence as bridge
from test_miner_champion import closing, contest, register_launch, screen_round
from test_miner_champion_records import (
    archive, assignment, baseline, deposit_data, fixture_chain, fixture_pool, prepay, transfer_sources,
)
from tests.lab_arena.collection_funding_concentration_pg_test import (  # noqa: F401
    current, db, funding, install, pool, ranked_pool,
)
from tools.miner_training import access, champion, registration, sponsor
from tools.miner_training.benchmark import write
from tools.miner_training.screen import canonical, commitment


def signed_opening(x, authority, gateway, key, entry):
    snapshot = access._observe(fixture_chain())
    terms = dict(round_id="test-1", release_sha256=canonical(program.RELEASE),
                 previous=canonical(champion.status(x.trust)), parent=x.policy["genesis"],
                 reference=x.policy["reference"], uid=1, hotkey=key.ss58_address,
                 owner=snapshot["coldkeys"][1],
                 commitment=registration.commitment("test-1", key.ss58_address,
                                                    entry["adapter"], entry["recipe"]))
    record = dict(schema=program.SCHEMA, approval_sha256=canonical(terms), accepted_at=int(champion.time.time()) - 60,
                  block=snapshot["block_number"], block_hash=snapshot["block_hash"],
                  **{k: terms[k] for k in ("round_id", "release_sha256", "hotkey", "commitment")})
    receipt = sign_document(gateway, sponsor.unsigned(record, program.RECEIPT), hash_field=program.RECEIPT)
    return seal(authority, snapshot, [registration.consent(key, terms)], [receipt])


def seal(authority, snapshot, entries, registrations):
    body = dict(schema=registration.SCHEMA, snapshot=snapshot,
                issued=int(champion.time.time()) - 40, entries=entries, registrations=registrations)
    return sign_document(authority, sponsor.unsigned(body, registration.OPENING_HASH),
                         hash_field=registration.OPENING_HASH)


@pytest.fixture
def enrolled(contest, monkeypatch):
    authority = LocalSigner.generate()
    monkeypatch.setattr(registration, "SOURCE_PUBLIC_KEY_DER", authority.public_key_der)
    gateway = LocalSigner.generate()
    monkeypatch.setattr(program, "GATEWAY_PUBLIC_KEY_DER", gateway.public_key_der)
    monkeypatch.setattr(muse_rewards, "REVIEWER_PUBLIC_KEY_DER", LocalSigner.generate().public_key_der)
    manifest = dict(build=sponsor.build_digest(), **{name: canonical(name) for name in program.REQUIRED})
    release = dict(round_id="test-1", previous=canonical(champion.status(contest.trust)),
                   parent=contest.policy["genesis"], reference=contest.policy["reference"],
                   opens=int(champion.time.time()) - 100, closes=int(champion.time.time()) - 50,
                   terms_sha256=canonical(program.TERMS), manifest_sha256=canonical(manifest))
    monkeypatch.setattr(program, "RELEASE", release)
    monkeypatch.setattr(program, "MANIFEST", manifest)
    key = Keypair.create_from_uri("//Bob")
    entry = dict(adapter=canonical("entry"), recipe=canonical("recipe"),
                 hotkey=key.ss58_address, salt=canonical("salt"))
    return contest, authority, key, entry, signed_opening(contest, authority, gateway, key, entry)


def test_default_denies_unconfigured_source():
    with pytest.raises(ValueError, match="source"):
        registration.verify_opening({}, release_sha256=canonical(program.RELEASE))


def test_enrollment_cannot_swap_terms_candidate_or_permit(enrolled):
    x, authority, key, entry, original = enrolled
    digest = canonical(program.RELEASE)
    protocol = registration.verify_opening(original, release_sha256=digest)
    assert protocol == registration.protocol(original)
    with pytest.raises(ValueError):
        registration.verify_opening(original, release_sha256=canonical("other terms"))
    for fault in ("permit", "owner", "commitment", "issuer", "duplicate", "gateway", "missing"):
        bad = deepcopy(original)
        if fault == "permit":
            bad["snapshot"]["validator_permit"][1] = True
        if fault == "owner":
            bad["snapshot"]["coldkeys"][1] = bad["snapshot"]["coldkeys"][0]
        if fault == "commitment":
            bad["entries"][0]["terms"]["commitment"] = canonical("other")
        if fault == "duplicate":
            bad["entries"].append(bad["entries"][0])
        if fault == "gateway":
            bad["registrations"][0]["accepted_at"] -= 1
        if fault == "missing":
            bad["registrations"] = []
        sealed = seal(x.issuer if fault == "issuer" else authority, bad["snapshot"], bad["entries"],
                      bad["registrations"])
        with pytest.raises(ValueError):
            registration.verify_opening(sealed, release_sha256=digest)


def run_round(enrolled):
    x, authority, key, entry, opening = enrolled
    protocol = registration.verify_opening(opening, release_sha256=canonical(program.RELEASE))
    sealed = dict(hotkey=key.ss58_address, commitment=commitment(protocol, **entry))
    offer = sponsor.offer(key, protocol, sealed, sha256(deposit_data(sealed)).hexdigest(), 1500)
    slate = dict(parent=x.policy["genesis"], protocol=protocol, reference=x.policy["reference"],
                 entries=[entry], offers=[offer])
    pool = fixture_pool(sponsor.FAMILIES, "discovery")
    holdout = fixture_pool(x.policy["families"], "confirmation")
    source = x.root / "orig"
    baseline(source, x.reviewer, slate, pool, holdout)
    with champion.ledger(x.trust) as (db, state):
        lock = champion.request(db, state, x.trust, slate, pool, holdout, source)
    lock = sign_document(x.issuer, lock, hash_field=champion.ROUND_HASH)
    work = source / entry["adapter"]
    prepay(work, x.billing, offer, protocol, canonical(lock), 192, "discovery", issuer=x.issuer)
    write(source / "assignment.json", assignment(x.issuer, "discovery", canonical(lock)))
    draw = champion.begin(x.trust, slate, pool, holdout, lock, source)
    launch = register_launch(x, work)
    archive(work, champion.entrant(draw, 0), x.recorder, x.billing, x.reviewer, gain="quality", launch=launch)
    nominated = champion.compare(x.trust, source)
    final = x.root / "1"
    prepay(final, x.billing, offer, protocol, canonical(nominated),
           x.policy["families"] * 6, "confirmation", issuer=x.issuer)
    transfer_sources(source, final)
    write(final / "assignment.json", assignment(x.issuer, "confirmation", canonical(nominated)))
    state = champion.confirm_draw(x.trust, holdout, final)
    closed = closing(x, state, "quality")
    assert closed["stage"] == "replaced" and closed["emission_bps"] == 0
    return canonical(closed), source, final, pool, holdout


def test_replay_rechecks_originals_and_never_self_authorizes(enrolled):
    x, _, key, entry, opening = enrolled
    args = run_round(enrolled)
    kw = dict(expected_parent=x.policy["genesis"], release_sha256=canonical(program.RELEASE))
    report = bridge.replay_candidate(opening, *args, **kw)
    term = bridge.reviewed_term(opening, *args, first_epoch=26600, end_epoch=26740, reserve_floor_microusd=100)
    assert term["result"] == report and term["release_sha256"] == canonical(program.RELEASE)
    with pytest.raises(ValueError, match="period"):
        bridge.reviewed_term(opening, *args, first_epoch=26600, end_epoch=26741, reserve_floor_microusd=100)
    offline = bridge.replay_closed_round(*args, expected_parent=x.policy["genesis"])
    assert offline["emission_bps"] == 0 and not offline["production"] and not offline["authorized"]
    assert offline["score_sha256"] == report["score_sha256"]
    assert report["hotkey"] == key.ss58_address and report["round_id"] == "test-1"
    assert report["owner"] == opening["entries"][0]["terms"]["owner"] and report["uid"] == 1
    assert set(report) == {"round_id", "uid", "owner", "hotkey", "evidence_sha256", "eligibility_sha256",
                           "score_sha256", "confirmation_sha256"}
    assert bridge.replay_candidate(opening, *args, **kw) == report
    with pytest.raises(ValueError):
        bridge.replay_candidate(opening, *args, **dict(kw, expected_parent=canonical("other")))
    with pytest.raises(ValueError):
        bridge.replay_candidate(opening, *args[:3], args[4], args[3], **kw)
    for path in (args[1] / entry["adapter"] / "reservation.json", args[1] / "assignment.json",
                 args[2] / "assignment.json", args[2] / "reservation.json"):
        raw = path.read_bytes()
        doc = json.loads(raw)
        doc["signature"]["signature_b64"] = "AA=="
        path.write_text(json.dumps(doc))
        with pytest.raises(ValueError):
            bridge.replay_candidate(opening, *args, **kw)
        path.write_bytes(raw)
    path = args[2] / "audit.json"
    doc = json.loads(path.read_bytes())
    path.write_text(json.dumps(dict(doc, inventory=canonical("different"))))
    with pytest.raises(ValueError):
        bridge.replay_candidate(opening, *args, **kw)


def test_authentic_shadow_win_cannot_be_relabeled(enrolled):
    x, _, _, _, opening = enrolled
    state = screen_round(x, "prior", ["quality"])
    done = closing(x, state, "quality")
    assert done["stage"] == "replaced"
    with pytest.raises(ValueError, match="protocol"):
        bridge.replay_candidate(opening, canonical(done), x.root / "prior", x.root / "1", {}, {},
                                expected_parent=x.policy["genesis"], release_sha256=canonical(program.RELEASE))


def test_opening_requires_every_entry_and_exact_source_record(enrolled):
    x, source, _, _, approved = enrolled
    entry, = approved["entries"]
    receipt, = approved["registrations"]
    terms = entry["terms"]
    row = {k: v for k, v in receipt.items() if k not in (program.RECEIPT, "signature", "approval_sha256")}

    class DB:
        def cursor(self):
            from contextlib import nullcontext
            return nullcontext(self)

        def execute(self, sql, params):
            assert "muse_signed_entries" in sql and "muse_round_authority" in sql
            assert "stopped_at IS NULL" in sql and "frozen_at IS NOT NULL" in sql
            assert params == ("test-1", canonical(program.RELEASE), program.RELEASE["opens"],
                              program.RELEASE["closes"])

        def fetchall(self):
            return [(entry, row, terms["hotkey"], terms["owner"], terms["uid"], terms["commitment"])]

    db = DB()
    unsigned = bridge.opening_request(db, fixture_chain(), [receipt])
    assert "signature" not in unsigned
    opened = sign_document(source, unsigned, hash_field=registration.OPENING_HASH)
    assert registration.verify_opening(opened, release_sha256=canonical(program.RELEASE), fresh=True)
    with pytest.raises(ValueError):
        bridge.opening_request(db, fixture_chain(), [])
    with pytest.raises(ValueError):
        bridge.opening_request(db, fixture_chain(), [receipt, receipt])
    row["block"] += 1
    with pytest.raises(ValueError):
        bridge.opening_request(db, fixture_chain(), [receipt])


def test_lost_registration_cannot_be_recreated_from_the_files(enrolled):
    x, _, _, _, opening = enrolled
    args = run_round(enrolled)
    with champion.ledger(x.trust) as (db, state):
        db.execute("DELETE FROM champion_launches")
    with pytest.raises(ValueError, match="registered launch"):
        bridge.replay_candidate(opening, *args, expected_parent=x.policy["genesis"],
                                release_sha256=canonical(program.RELEASE))


def test_durable_read_does_not_lock_or_accept_a_changed_journal(enrolled, monkeypatch):
    x, _, _, _, opening = enrolled
    args = run_round(enrolled)
    checked = champion.check_assets

    def overlap(*a, **kw):
        checked(*a, **kw)
        with champion.ledger(x.trust) as (db, _):
            db.execute("DELETE FROM champion_sources")

    monkeypatch.setattr(champion, "check_assets", overlap)
    with pytest.raises(ValueError, match="ledger changed"):
        bridge.replay_candidate(opening, *args, expected_parent=x.policy["genesis"],
                                release_sha256=canonical(program.RELEASE))


@pytest.mark.parametrize("validator_owner", ["Frank", "George"])
def test_losing_entrant_cannot_control_confirmation(enrolled, validator_owner):
    """The new validator owner matches either the loser's coldkey or hotkey."""
    x, _, key, entry, opening = enrolled
    protocol = registration.protocol(opening)
    sealed = dict(hotkey=key.ss58_address, commitment=commitment(protocol, **entry))
    offer = sponsor.offer(key, protocol, sealed, sha256(deposit_data(sealed)).hexdigest(), 1500)
    original = opening["snapshot"]
    head = canonical("confirmation")
    doc = assignment(x.issuer, "confirmation", head, owners=("Dave", "Eve", "Frank", validator_owner))
    # The receipt is real and checks out for the finalist in isolation.
    only = access.verify(doc, x.trust, "confirmation", head, [offer])
    state = dict(stage="confirmation", plan={"protocol": protocol}, assignment=only)
    write(x.root / "assignment.json", doc)
    former = dict(hotkey=original["hotkeys"][2], owner=original["coldkeys"][2], uid=2)
    cohort = dict(opening, entries=[*opening["entries"], {"terms": former}])
    prior = {r["terms"]["hotkey"]: r["terms"]["owner"] for r in cohort["entries"]}
    with pytest.raises(ValueError, match="prior miner conflict"):
        access.verify(doc, x.trust, "confirmation", head, [offer], prior_owners=prior)
    with pytest.raises(ValueError, match="prior miner conflict"):
        bridge._assignment(x.root, x.trust, state, head, [offer], cohort)
    # The offline diagnostic has no enrollment. It still checks the same
    # complete owner map read from the authenticated discovery assignment.
    with pytest.raises(ValueError, match="prior miner conflict"):
        bridge._assignment(x.root, x.trust, state, head, [offer], None, prior_owners=prior)


def test_expired_enrollment_is_only_historical_evidence(enrolled, monkeypatch):
    _, _, _, _, opening = enrolled
    pin = canonical(program.RELEASE)
    from types import SimpleNamespace
    from tools.miner_training import custody

    deadline = opening["issued"] + custody.FRESH_SECONDS
    monkeypatch.setattr(registration, "time", SimpleNamespace(time=lambda: deadline))
    with pytest.raises(ValueError, match="inactive registration"):
        registration.verify_opening(opening, release_sha256=pin, fresh=True)
    assert registration.verify_opening(opening, release_sha256=pin) == registration.protocol(opening)


def test_only_a_committed_frozen_roster_can_open(funding, enrolled):
    p = funding
    install(p, 1274)
    _, _, _, _, enrolled_source = enrolled
    request, = enrolled_source["entries"]
    receipt, = enrolled_source["registrations"]
    terms = request["terms"]
    release = program.RELEASE
    pin = canonical(release)
    stored = {k: v for k, v in receipt.items() if k not in (program.RECEIPT, "signature", "approval_sha256")}
    p.sql("INSERT INTO public.muse_round_authority(round_id,release_sha256,opens,closes) VALUES (%s,%s,%s,%s)",
          (release["round_id"], pin, release["opens"], release["closes"]), owner=True)
    p.sql("INSERT INTO public.muse_signed_entries(round_id,hotkey,owner_key,uid,commitment,original,receipt) "
          "VALUES (%s,%s,%s,%s,%s,%s::jsonb,%s::jsonb)",
          (terms["round_id"], terms["hotkey"], terms["owner"], terms["uid"], terms["commitment"],
           json.dumps(request), json.dumps(stored)), owner=True)

    def read_only():
        with connection_scope(p.driver.connect(**p.dsn)) as conn, conn, conn.cursor() as cur:
            cur.execute("SET TRANSACTION READ ONLY")
            return bridge.opening_request(conn, fixture_chain(), [receipt])

    with pytest.raises(ValueError, match="missing or incomplete registrations"):
        read_only()
    p.sql("SELECT public.muse_freeze_roster_v1(%s)", (pin,))
    assert read_only()["entries"] == [request]
    p.sql("UPDATE public.muse_round_authority SET stopped_at=clock_timestamp()", owner=True)
    with pytest.raises(ValueError, match="missing or incomplete registrations"):
        read_only()
