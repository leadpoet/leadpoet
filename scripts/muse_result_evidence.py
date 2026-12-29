"""Private, read-only replay of a closed Muse workflow round.

Only a source-signed prospective enrollment committed in the *original* offer
protocol can produce candidate evidence. The reward signer must separately
verify the final owner, public release, transition and settlement. No secrets,
tasks, weights, messages or scoring details are returned to applicants.
"""
from pathlib import Path
import time

from tools.miner_training import access, audit, champion, confirmation, custody, draw
from tools.miner_training import funding, receipts, registration, results, shadow, sponsor
from tools.miner_training.adapter import read_regular_file
from tools.miner_training.intake import _json
from tools.miner_training.screen import canonical, digest, fields, require, validate_plan


def opening_request(db, chain, registrations):
    """Independent source operator only. Never accept a client roster.

    Use an authenticated read-only database connection, the operator's own
    finalized Finney chain, and the gateway-signed receipts. The signer must
    retain and sign this exact return once, before any technical offer.

    A non-reveal, missing receipt or failed verification stops the round.
    Never trim, reorder, reseal, replace or redraw around an absent entrant.
    Preserve all prior commitments and use the existing cancellation and
    accounting process for outstanding holds. A later round needs new terms.
    """
    from lab_arena import glimmer_program as program

    status = program.status()
    release, pin = status["release"], status["release_sha256"]
    require(release and time.time() >= release["closes"], "registration period not closed")
    require(chain.config.netuid == 71 and chain.config.network_name == "finney", "wrong registration chain")
    with db.cursor() as cur:
        cur.execute("""SELECT e.original,e.receipt,e.hotkey,e.owner_key,e.uid,e.commitment
          FROM public.muse_signed_entries e JOIN public.muse_round_authority a USING(round_id)
          WHERE a.round_id=%s AND a.release_sha256=%s AND a.opens=%s AND a.closes=%s
          AND a.stopped_at IS NULL AND a.frozen_at IS NOT NULL
          AND a.frozen_at BETWEEN to_timestamp(a.closes) AND clock_timestamp()
          ORDER BY e.uid""", (release["round_id"], pin, release["opens"], release["closes"]))
        rows = cur.fetchall()
    require(1 <= len(rows) == len(registrations) <= sponsor.MAX_ENTRIES, "missing or incomplete registrations")
    by_key = {r["hotkey"]: r for r in registrations}
    require(len(by_key) == len(rows), "duplicate receipt")
    entries, signed = [], []
    for original, stored, key, owner, uid, commitment in rows:
        terms = original["terms"]
        require(terms["hotkey"] == key and terms["owner"] == owner and terms["uid"] == uid
                and terms["commitment"] == commitment and key in by_key, "wrong registered entry")
        receipt = by_key[key]
        record = {k: v for k,v in receipt.items() if k not in ("signature", program.RECEIPT, "approval_sha256")}
        require(canonical(record) == canonical(stored), "wrong original receipt")
        signed.append(receipt)
        entries.append(original)
    body = dict(schema=registration.SCHEMA, snapshot=access._observe(chain),
                issued=int(time.time()), entries=entries, registrations=signed)
    registration._validate(body, pin, fresh=True)
    return sponsor.unsigned(body, registration.OPENING_HASH)


def _events(db, trust, closure, parent):
    initial = champion.genesis(trust)
    head, = db.execute("SELECT digest FROM champion_events ORDER BY rowid DESC LIMIT 1").fetchone() or (None,)
    require(digest(closure) == head, "not the current closure")
    events = []
    for stage in ("replaced", "confirmation", "nominated", "discovery"):
        found = db.execute("SELECT previous,record FROM champion_events WHERE digest=?", (head,)).fetchone()
        require(found, "missing evidence chain")
        previous, raw = found
        row = _json(raw)
        require(canonical(row) == head and row["previous"] == previous and row["stage"] == stage
                and row["policy"] == initial["policy"] and row["reference"] == initial["reference"]
                and canonical({k: row[k] for k in champion.HOLD}) == canonical(champion.HOLD),
                "wrong technical lineage")
        events.append(row)
        head = previous
    prior = initial
    if head != canonical(initial):
        saved = db.execute("SELECT record FROM champion_events WHERE digest=?", (digest(head),)).fetchone()
        require(saved, "missing predecessor")
        prior = _json(saved[0])
        require(canonical(prior) == head and prior["stage"] in ("replaced", "cancelled", "retained")
                and prior["policy"] == initial["policy"], "wrong predecessor")
    require(prior["champion"] == digest(parent) and all(s["champion"] == parent for s in events[1:])
            and events[0]["incumbent"] == parent
            and all(type(s["round"]) is int and s["round"] == prior["round"] + 1 for s in events),
            "wrong incumbent or round")
    return tuple(reversed(events))


def _assignment(folder, trust, state, head, offers, opening, *, prior_owners=None):
    # Recheck the original signatures. access.verify checks the live clock at
    # admission, whereas a closed assignment is necessarily historical here.
    doc = receipts.signed(folder, "assignment.json", access.ASSIGNMENT_HASH, sponsor.LEASE_HASH, trust)
    fields(doc, "network stage head validator issued snapshot acceptance " + access.ASSIGNMENT_HASH + " signature")
    signed = {k: doc[k] for k in ("network", "stage", "head", "validator", "issued")}
    require(doc["network"] == "finney" and doc["head"] == head and doc["stage"] == state["stage"]
            and type(doc["issued"]) is int and 0 < doc["issued"] <= champion.time.time()
            and access.wallet_signature_verifier(doc["validator"], doc["acceptance"], access._message(signed)),
            "invalid assignment acceptance")
    graph, uid = access._snapshot(doc["snapshot"], doc["validator"])
    owners = {}
    identities = {doc["validator"], graph.coldkeys[uid]}
    sponsor.check_hotkey(graph.coldkeys[uid])
    # All registered entrants matter even when only the finalist receives a
    # confirmation lease. An independent validator must not share an identity
    # with a losing miner or that miner's original owner.
    if opening is not None:
        enrolled = {r["terms"]["hotkey"]: r["terms"]["owner"] for r in opening["entries"]}
        require(prior_owners is None or enrolled == prior_owners, "different discovery owners")
        prior_owners = enrolled
    if state["stage"] == "confirmation":
        require(prior_owners and identities.isdisjoint(prior_owners)
                and identities.isdisjoint(prior_owners.values()), "prior miner conflict")
    for offer in offers:
        miner = sponsor.verify_offer(state["plan"]["protocol"], offer)
        slot = access.uid_for_hotkey(graph, miner)
        require(slot is not None and identities.isdisjoint((miner, graph.coldkeys[slot])), "assignment conflict")
        sponsor.check_hotkey(graph.coldkeys[slot])
        require(prior_owners is None or prior_owners.get(miner) == graph.coldkeys[slot],
                "miner ownership changed")
        owners[miner] = graph.coldkeys[slot]
        identities.update((miner, owners[miner]))
    expected = dict(validator=doc["validator"], validator_owner=graph.coldkeys[uid], owners=owners,
                    issued=doc["issued"], block=graph.block_number, block_hash=graph.block_hash,
                    receipt=doc[access.ASSIGNMENT_HASH])
    require(canonical(state["assignment"]) == canonical(expected), "assignment differs")
    if opening is not None:
        first = opening["snapshot"]
        require(opening["issued"] <= doc["issued"] and
                (first["block_number"] < graph.block_number or
                 (first["block_number"] == graph.block_number and first["block_hash"] == graph.block_hash)),
                "registration did not precede assignment")
        registration.check_membership(doc["snapshot"], opening["entries"])


def _used(db, owner, refs):
    refs = list(refs)
    require(len(refs) == len(set(refs)), "reused evidence")
    for start in range(0, len(refs), 400):
        chunk = refs[start:start+400]
        marks = ",".join("?" for _ in chunk)
        total, = db.execute(f"SELECT count(*) FROM used WHERE owner=? AND ref IN ({marks})",
                            (owner, *chunk)).fetchone()
        require(total == len(chunk), "missing funding or receipt history")


def _run(db, trust, scope, folder, offer, opening, *, head, stage, **shared):
    grant = receipts.reservation(folder, trust)
    receipts.check_offer(grant, offer)
    plan = scope["plan"]
    reservation = scope["reservation"]
    require(grant[receipts.RESERVE_HASH] == reservation and grant["protocol"] == plan["protocol"]
            and grant["head"] == head and grant["stage"] == stage and grant["workload"] == "workflows"
            and grant["cases"] == len(plan["cases"]) and grant["limits"] == scope["baseline"]["limits"],
            "funding does not cover this stage")
    registered = champion._launch_record(db, trust, reservation)
    require(registered and registered["certificate"]["head"] == canonical(scope)
            and registered["certificate"]["limits"] == grant["limits"], "missing original registered launch")
    launch = registered["launch"]
    access.verify_launch(launch, scope["assignment"], registered=True)
    require(grant["issued"] <= launch["issued"] <= launch["registered"] <= receipts.handoff_by(grant),
            "invalid launch clock")
    if opening is not None:
        require(grant["issued"] >= opening["issued"], "funded before enrollment")
        registration.check_membership(launch["snapshot"], opening["entries"])
    worker = receipts.worker_evidence(folder, grant, launch, scope["baseline"]["hardware"])
    _used(db, reservation, [grant["deposit"], grant["claim"], grant["hard_cap"], *worker])
    passes, proof, refs, attempts = receipts.reconstruct(scope, folder, trust, **shared)
    require(proof["launch"] == canonical(launch), "different launch")
    return grant, passes, proof, [*refs, *attempts]


def _draws(db, trust, first, final, pool, holdout, sources):
    lock = first["lock"]
    require(lock["mode"] == "workflows" and lock["build"] == sponsor.build_digest()
            and final["build"] == lock["build"], "require original workflow build")
    require(champion.identifiers(pool, pool).isdisjoint(champion.identifiers(holdout, holdout)),
            "overlapping confirmation")
    registered = db.execute("SELECT identity,owner,cumulative FROM champion_registry")
    require(not draw.check_sources(sources, pool, holdout, registered), "unregistered source")
    retired = {k for k, in db.execute("SELECT id FROM retired")}
    for state, batch, kind, n in ((first, pool, "discovery", sponsor.FAMILIES),
                                  (final, holdout, "confirmation", trust["champion"]["families"])):
        plan = state["plan"]
        validate_plan(plan, canonical(plan))
        picked = champion.identifiers(batch, plan["cases"])
        require(picked <= retired and lock[kind] == lock["baseline"]["pool_review"][kind]
                and draw.select(batch, lock[kind], state["seed"], n, retired - picked, workflows=True) == plan["cases"],
                "private draw mismatch")


def _replay(db, trust, events, directory, folder, pool, holdout, opening):
    first, nomination, final, closed = events
    plan, lock = first["plan"], first["lock"]
    slate = dict(offers=first["offers"], **{k: plan[k] for k in ("protocol", "parent", "reference", "entries")})
    champion.verify(lock, champion.ROUND_HASH, sponsor.LEASE_HASH, trust)
    baseline, sources = receipts.baseline(directory, trust, slate)
    require(lock["scope"] == champion.RULES and lock["previous"] == first["previous"]
            and canonical(slate) == lock["slate"] and canonical(baseline) == canonical(lock["baseline"])
            and canonical(baseline) == canonical(final["baseline"])
            and plan["reference"] == first["reference"] and plan["parent"] == first["champion"]
            and plan["sealed"] == [o["sealed"] for o in first["offers"]], "incorrect discovery lock")
    receipts.baseline_originals(folder, baseline)
    _draws(db, trust, first, final, pool, holdout, sources)
    _assignment(directory, trust, first, canonical(lock), first["offers"], opening)
    _used(db, lock[champion.ROUND_HASH], [plan["protocol"], *(o["lease"] for o in first["offers"])])
    if opening is not None:
        pins = [trust[k] for k in (sponsor.LEASE_HASH, sponsor.RETURN_HASH, custody.PROOF_HASH,
                                   funding.FUND_HASH, receipts.AUDIT_HASH)]
        require(registration.SOURCE_PUBLIC_KEY_DER not in
                {custody.check_pin(k) for k in [*pins, *baseline["readers"].values()]}, "source authority overlaps")
    reports, windows, originals, paths, payers = [], [], [], set(), {}
    shared = dict(cohort_grades={}, passed_drafts={})
    for i, offer in enumerate(first["offers"]):
        scope = champion.entrant(first, i)
        adapter = scope["finalist"]
        grant, passes, proof, refs = _run(db, trust, scope, directory / adapter, offer, opening,
                                          head=canonical(lock), stage="discovery", **shared)
        source = db.execute("SELECT directory FROM champion_sources WHERE reservation=? AND parent=? "
                            "AND lease=? AND adapter=?", (scope["reservation"], plan["parent"],
                                                          offer["lease"], adapter)).fetchone()
        require(source, "missing source custody")
        paths.add(source[0])
        payers[adapter] = grant["payer_id"]
        originals.extend(refs)
        windows.append((proof["device"], proof["started"], proof["finished"]))
        measured = confirmation.discover(scope["plan"], passes, canonical(scope["plan"]),
                                         cohort=len(first["offers"]), limits=baseline["limits"])
        reports.append(dict(measured, proof=proof))
    require(len(paths) == 1 and len(set(payers.values())) == len(first["offers"]), "changed assets or payer overlap")
    exposed = db.execute("SELECT directory,lease,adapter FROM champion_sources JOIN champion_launches "
                         "USING(reservation) WHERE parent=?", (plan["parent"],))
    others = [item for item in exposed if item[2] not in payers]
    champion.check_assets(Path(paths.pop()), slate, exposed=others)
    sponsor.exclusive_windows(windows)
    _used(db, canonical(first), originals)
    report = results.shortlist(canonical(plan), reports)
    winner = report["review"]
    require(winner and winner == nomination["finalist"] == final["finalist"] == closed["champion"] == closed["finalist"]
            and canonical(report) == nomination["report"], "wrong winner or shortlist")
    ix = next(i for i, r in enumerate(plan["entries"]) if r["adapter"] == winner)
    single = dict(plan, cases={}, entries=[plan["entries"][ix]], sealed=[plan["sealed"][ix]])
    signals = reports[ix]["signals"]
    offer = first["offers"][ix]
    require(canonical(nomination["plan"]) == canonical(single) and nomination["offer"] == offer
            and signals == nomination["signals"] == final["signals"]
            and nomination["payer_id"] == payers[winner]
            and canonical(final["plan"]) == canonical(dict(single, cases=final["plan"]["cases"])),
            "changed confirmation scope")
    require(nomination["owners"] == first["assignment"]["owners"], "changed nomination owners")
    _assignment(folder, trust, final, canonical(nomination), [offer], opening,
                prior_owners=first["assignment"]["owners"])
    grant, passes, proof, refs = _run(db, trust, final, folder, offer, opening,
                                      head=canonical(nomination), stage="confirmation")
    require(grant["payer_id"] == payers[winner] and final["assignment"]["owners"][offer["sealed"]["hotkey"]]
            == first["assignment"]["owners"][offer["sealed"]["hotkey"]], "changed owner or payer")
    result = confirmation.confirm(final["plan"], passes, canonical(final["plan"]), limits=baseline["limits"])
    claims = sorted(set(signals).intersection(result["signals"]))
    body = dict(scope=champion.RULES, previous=canonical(final), proof=proof, result=result, claims=claims)
    require(claims and claims == closed["claims"], "no repeated improvement")
    scope, expected = audit.collect(final, body, folder, trust)
    proof["audit"], agrees = audit.verify(folder, trust, scope, expected)
    require(agrees, "independent disagreement")
    review = closed["review"]
    champion.verify(review, champion.REVIEW_HASH, sponsor.RETURN_HASH, trust)
    require(canonical(sponsor.unsigned(body, champion.REVIEW_HASH)) ==
            canonical({k: v for k, v in review.items() if k != "signature"}), "review mismatch")
    _used(db, proof["audit"], [canonical([receipts.AUDIT_HASH, canonical(final)]), canonical(proof["audit"])])
    _used(db, review[champion.REVIEW_HASH], refs)
    return ix, canonical(report), canonical(review)


def _read(closure, directory, folder, pool, holdout, expected_parent, opening):
    trust = _json(read_regular_file(shadow.TRUST))
    with champion.ledger(trust) as (db, _):
        # Do not retain the issuer's writer lock over the full archive replay.
        # Any intervening committed transaction invalidates this read.
        version = db.execute("PRAGMA data_version").fetchone()
        db.rollback()
        db.execute("PRAGMA query_only=1")
        events = _events(db, trust, closure, expected_parent)
        if opening is not None:
            plan = events[0]["plan"]
            require(plan["protocol"] == registration.protocol(opening), "not a prospective protocol")
            for row, entry in zip(opening["entries"], plan["entries"], strict=True):
                terms = row["terms"]
                require(terms["parent"] == expected_parent and terms["previous"] == events[0]["previous"]
                        and terms["reference"] == plan["reference"] and terms["hotkey"] == entry["hotkey"]
                        and terms["commitment"] == registration.commitment(
                            terms["round_id"], entry["hotkey"], entry["adapter"], entry["recipe"]),
                        "wrong registered commitment")
        result = _replay(db, trust, events, Path(directory), Path(folder), pool, holdout, opening)
        require(db.execute("PRAGMA data_version").fetchone() == version, "ledger changed during replay")
        return result


def replay_closed_round(closure, discovery_dir, confirmation_dir, pool, holdout, *, expected_parent):
    """Technical evidence for the operator. Always non-payable, even on a win."""
    _, score, review = _read(closure, discovery_dir, confirmation_dir, pool, holdout, expected_parent, None)
    return dict(**champion.HOLD, closure=closure, score_sha256=score, confirmation_sha256=review)


def replay_candidate(opening, closure, discovery_dir, confirmation_dir, pool, holdout, *,
                     expected_parent, release_sha256):
    """Return proof commitments only. The calling policy pins the release and parent.

    A valid historical funding or registration window cannot establish present
    eligibility. At each quote the separate award verifier must check the
    current finalized owner and permit, signed term, prior settlement and votes.
    """
    registration.verify_opening(opening, release_sha256=release_sha256)
    index, score, review = _read(closure, discovery_dir, confirmation_dir, pool, holdout, expected_parent, opening)
    eligible = opening["entries"][index]["terms"]
    return dict(round_id=eligible["round_id"], owner=eligible["owner"], hotkey=eligible["hotkey"], uid=eligible["uid"],
                score_sha256=score, confirmation_sha256=review, eligibility_sha256=canonical(opening),
                evidence_sha256=canonical([opening, closure, score, review]))


def reviewed_term(opening, closure, discovery_dir, confirmation_dir, pool, holdout, *,
                  first_epoch, end_epoch, reserve_floor_microusd):
    """Construct the protected, redacted source for independent review.

    Output alone confers no entitlement. Publish only the identical result via
    the reviewed canonical release and the matching restricted database receipt.
    Never accept an externally supplied winner, proof hashes or raw model output.
    """
    from lab_arena import glimmer_program
    from leadpoet_canonical import muse_rewards

    release = glimmer_program.RELEASE
    require(release is not None, "no approved Glimmer release")
    glimmer_program._eligible(release, glimmer_program.MANIFEST)
    require(type(first_epoch) is int and first_epoch >= 2 and type(end_epoch) is int
            and first_epoch < end_epoch <= first_epoch + muse_rewards.TERM_EPOCHS
            and type(reserve_floor_microusd) is int and reserve_floor_microusd >= 1,
            "invalid residual award period")
    result = replay_candidate(opening, closure, discovery_dir, confirmation_dir, pool, holdout,
                              expected_parent=release["parent"], release_sha256=canonical(release))
    require(set(result) == set(muse_rewards.RESULT_FIELDS) and result["round_id"] == release["round_id"],
            "result is for another release")
    return dict(result=result, first_epoch=first_epoch, end_epoch=end_epoch,
                reserve_floor_microusd=reserve_floor_microusd, release_sha256=canonical(release))
