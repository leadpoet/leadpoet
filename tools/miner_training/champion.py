"""One offline Glimmer champion from verified discovery and fresh confirmation.

Only a private research lineage changes here. A win cannot deploy a model,
move funds, claim a job, change emissions or submit weights.
"""

import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import secrets
import time

from . import access, audit, confirmation, custody, draw, funding, receipts, results, shadow, sponsor
from .adapter import read_regular_file
from .benchmark import write
from .intake import _json, check_assets
from .screen import BASE, canonical, digest, fields, read, require, reveal, validate_plan

RULES = "sn71.glimmer.single-champion.v7"
ROUND_HASH = "glimmer_champion_round_hash"
REVIEW_HASH = "glimmer_champion_review_hash"
STOP_HASH = "glimmer_champion_stop_hash"
LAUNCH_HASH = "glimmer_champion_launch_hash"
MIN_FAMILIES = 5120
HOLD = dict(scope=RULES, emission_bps=0, authorized=False, production=False, training=False)


def genesis(trust):
    policy = trust["champion"]
    fields(policy, "genesis reference families")
    require(type(policy["families"]) is int and policy["families"] >= MIN_FAMILIES,
            "confirmation below registered floor")
    keys = (sponsor.LEASE_HASH, sponsor.RETURN_HASH, funding.FUND_HASH, custody.PROOF_HASH, receipts.AUDIT_HASH)
    require(len({custody.check_pin(trust[k]) for k in keys}) == len(keys), "separate custody required")
    return dict(**HOLD, stage="ready", champion=digest(policy["genesis"]), round=0,
                policy=canonical([RULES, BASE, policy, [trust[k]['hash'] for k in keys]]), reference=digest(policy["reference"]))


@contextmanager
def ledger(trust):
    """One writer across issuer, scorer and cancellation. Never reset on restart."""
    initial = genesis(trust)
    with funding.journal() as db:
        db.execute("""CREATE TABLE IF NOT EXISTS champion_events (
            previous TEXT PRIMARY KEY, digest TEXT UNIQUE, record TEXT NOT NULL)""")
        db.execute("CREATE TABLE IF NOT EXISTS retired (id TEXT PRIMARY KEY)")
        db.execute("""CREATE TABLE IF NOT EXISTS champion_registry (
            identity TEXT PRIMARY KEY, owner TEXT NOT NULL, cumulative INTEGER NOT NULL)""")
        db.execute("""CREATE TABLE IF NOT EXISTS champion_launches (
            reservation TEXT PRIMARY KEY, digest TEXT UNIQUE NOT NULL, record TEXT NOT NULL)""")
        db.execute("""CREATE TABLE IF NOT EXISTS champion_sources (
            reservation TEXT PRIMARY KEY, parent TEXT NOT NULL, directory TEXT NOT NULL,
            lease TEXT NOT NULL, adapter TEXT NOT NULL)""")
        row = db.execute("SELECT digest,record FROM champion_events ORDER BY rowid DESC LIMIT 1").fetchone()
        state = json.loads(row[1]) if row else initial
        require(state["policy"] == initial["policy"] and (not row or canonical(state) == row[0]),
                "changed policy or damaged head")
        yield db, state


def status(trust):
    with ledger(trust) as (_, state):
        return state


def append(db, state, stage, *, winner=None, **details):
    previous = canonical(state)
    event = dict(**HOLD, stage=stage, champion=winner or state["champion"],
                 round=state["round"] + int(stage == "discovery"), previous=previous,
                 policy=state["policy"], reference=state["reference"], **details)
    db.execute("INSERT INTO champion_events VALUES (?,?,?)", (previous, canonical(event), json.dumps(event)))
    return event


def verify(document, kind, issuer, trust):
    sponsor.authority(document, kind, {**trust, kind: trust[issuer]})


def request(db, state, trust, slate, pool, holdout, records, mode="workflows", *, assets=None):
    """Prepare the lock without registering sources or drawing cases."""
    lock, _ = _lock(db, state, trust, slate, pool, holdout, records, mode, assets)
    return lock


def _lock(db, state, trust, slate, pool, holdout, records, mode, assets):
    """Bind the complete admitted cohort and both task pools before either draw."""
    require(state["stage"] in ("ready", "retained", "replaced", "cancelled"), "round in progress")
    require(mode in ("workflows", "action_probe"), "wrong discovery mode")
    fields(slate, "protocol reference parent offers entries")
    require(slate["parent"] == state["champion"] and slate["reference"] == state["reference"],
            "stale incumbent or schema")
    offers = slate["offers"]
    require(type(offers) is list and 1 <= len(offers) <= sponsor.MAX_ENTRIES, "invalid cohort")
    for offer in offers:
        sponsor.verify_offer(slate["protocol"], offer)
    roster = reveal(slate["entries"], slate["protocol"], [o["sealed"] for o in offers])
    require(slate["parent"] not in roster and len({o["lease"] for o in offers}) == len(offers),
            "incumbent or lease replay")
    # Registration, not the final score, authorizes disclosure. Cancellation
    # cannot remove a registered exposure. Unlaunched offers remain eligible.
    exposed = db.execute("""SELECT directory,lease,adapter FROM champion_sources
        JOIN champion_launches USING (reservation) WHERE parent=?""", (state["champion"],)).fetchall()
    require(all(adapter not in roster for _, _, adapter in exposed),
            "adapter already exposed against this incumbent")
    check_assets(records if assets is None else assets, slate, exposed=exposed)
    baseline, sources = receipts.baseline(records, trust, slate, mode=mode)
    retired = {row[0] for row in db.execute("SELECT id FROM retired")}
    discovery = canonical(pool)
    confirmation_pin = canonical(holdout)
    draw.available(pool, discovery, sponsor.FAMILIES, retired, workflows=mode == "workflows")
    draw.available(holdout, confirmation_pin, trust["champion"]["families"], retired, workflows=True)
    require(identifiers(pool, pool).isdisjoint(identifiers(holdout, holdout)), "overlapping confirmation pool")
    review = baseline["pool_review"]
    require(review["discovery"] == discovery and review["confirmation"] == confirmation_pin, "unreviewed pool")
    registered = db.execute("SELECT identity,owner,cumulative FROM champion_registry")
    additions = draw.check_sources(sources, pool, holdout, registered)
    return sponsor.unsigned(dict(scope=RULES, previous=canonical(state), slate=canonical(slate),
                                 build=sponsor.build_digest(), mode=mode, discovery=discovery,
                                 confirmation=confirmation_pin, baseline=baseline), ROUND_HASH), additions


def identifiers(pool, selected):
    """Retire both role assignments of every drawn family, even on cancellation."""
    families = {pool[key]["family"] for key in selected}
    ids = families.copy()
    for key, case in pool.items():
        if case["family"] in families:
            ids.add(key)
            if "input_sha256" in case:
                ids.update(case[field] for field in draw.WORKFLOW_PINS)
    return ids


def sample(db, pool, pin, count, context, *, workflows=True):
    """Take the draw once, after lock. Retire even if a later run is cancelled."""
    seed = canonical([RULES, context, secrets.token_hex(32)])
    used = {r[0] for r in db.execute("SELECT id FROM retired")}
    cases = draw.select(pool, pin, seed, count, used, workflows=workflows)
    retired = identifiers(pool, cases)
    db.executemany("INSERT INTO retired VALUES (?)", ((key,) for key in retired))
    return seed, cases


def quote(trust, offer, funding_info, *, records, slate=None, lock=None):
    """Build a miner-visible payment request without exporting a plan, seed or labels."""
    fields(funding_info, "budget prepaid_micros deposit hard_cap claim payer_id issued expires")
    state = status(trust)
    if lock is not None:
        verify(lock, ROUND_HASH, sponsor.LEASE_HASH, trust)
        require(lock["previous"] == canonical(state) and lock["slate"] == canonical(slate)
                and lock["build"] == sponsor.build_digest() and offer in slate["offers"], "wrong lock")
        baseline, _ = receipts.baseline(records, trust, slate, mode=lock["mode"])
        require(canonical(baseline) == canonical(lock["baseline"]) and
                all(baseline["pool_review"][key] == lock[key] for key in ("discovery", "confirmation")),
                "unreviewed baseline or pool")
        stage, head, protocol, count = "discovery", canonical(lock), slate["protocol"], sponsor.FAMILIES
    else:
        require(state["stage"] == "nominated" and state["offer"] == offer
                and state["payer_id"] == funding_info["payer_id"], "wrong finalist")
        require(state["build"] == sponsor.build_digest(), "different confirmation build")
        stage, head, protocol = "confirmation", canonical(state), state["plan"]["protocol"]
        count = trust["champion"]["families"]
        baseline = state["baseline"]
        receipts.baseline_originals(records, baseline)
    terms = dict(**funding_info, head=head, protocol=protocol, stage=stage, cases=count * 6,
                 workload=lock["mode"] if lock is not None else "workflows", limits=baseline["limits"],
                 lease=offer["lease"], hotkey=offer["sealed"]["hotkey"], terms=sponsor.ZERO)
    receipts.consent_message(terms)
    receipts.check_offer(terms, offer)
    require(time.time() < receipts.handoff_by(terms), "no time for approval")
    return sponsor.unsigned(terms, receipts.QUOTE_HASH)


def begin(trust, slate, pool, holdout, lock, records, *, assets=None):
    verify(lock, ROUND_HASH, sponsor.LEASE_HASH, trust)
    assets = Path(records if assets is None else assets).absolute()
    with ledger(trust) as (db, state):
        expected, additions = _lock(db, state, trust, slate, pool, holdout, records, lock["mode"], assets)
        require({k: v for k, v in lock.items() if k != "signature"} == expected, "wrong round lock")
        funding.consume(db, lock[ROUND_HASH], [slate["protocol"], *(o["lease"] for o in slate["offers"])])
        admissions = {
            entry["adapter"]: receipts.admit(db, records / entry["adapter"], trust, offer,
                                              canonical(lock), slate["protocol"], "discovery",
                                              sponsor.FAMILIES * 6, lock["baseline"]["limits"], mode=lock["mode"])
            for entry, offer in zip(slate["entries"], slate["offers"])
        }
        require(len({item["payer_id"] for item in admissions.values()}) == len(admissions),
                "duplicate funding account")
        # Keep only operator-local pointers. Compare original bytes again on
        # later draws without copying private weights into the database.
        db.executemany("INSERT INTO champion_sources VALUES (?,?,?,?,?)", (
            (admissions[entry["adapter"]][receipts.RESERVE_HASH], slate["parent"], str(assets),
             offer["lease"], entry["adapter"])
            for entry, offer in zip(slate["entries"], slate["offers"], strict=True)))
        assigned = access.verify(_json(read_regular_file(records / "assignment.json")), trust, "discovery",
                                 canonical(lock), slate["offers"])
        db.executemany("INSERT INTO champion_registry VALUES (?,?,?)",
                       ((key, *binding) for key, binding in additions.items()))
        require(all(receipts.active(grant) for grant in admissions.values()), "inactive funding")
        seed, cases = sample(db, pool, lock["discovery"], sponsor.FAMILIES, lock[ROUND_HASH],
                             workflows=lock["mode"] == "workflows")
        plan = dict(base=BASE, cases=cases, sealed=[o["sealed"] for o in slate["offers"]],
                    **{key: slate[key] for key in ("parent", "reference", "protocol", "entries")})
        validate_plan(plan, canonical(plan))
        return append(db, state, "discovery", lock=lock, seed=seed, plan=plan,
                      admissions=admissions, offers=slate["offers"], assignment=assigned)


def nominate(trust, bundle, directory, spool, assets, records):
    """Recompute the shortlist from sealed GPU returns. Never accept a ranking file."""
    state = status(trust)
    require(state["stage"] == "discovery", "no open discovery")
    plan, lock = state["plan"], state["lock"]
    require(lock["mode"] == "action_probe", "wrong discovery mode")
    require(lock["build"] == sponsor.build_digest() and canonical(bundle["plan"]) == canonical(plan),
            "wrong discovery build or plan")
    slate = {key: plan[key] for key in ("protocol", "reference", "parent", "entries")}
    require(canonical(dict(slate, offers=bundle["offers"])) == lock["slate"], "wrong roster")
    consumed = []
    receipts.baseline_originals(records, lock["baseline"])
    report = results.standings(bundle, directory, spool, trust, assets, admissions=state["admissions"])
    for candidate in report["results"]:
        adapter = candidate["adapter"]
        key = state["admissions"][adapter][receipts.RESERVE_HASH]
        with ledger(trust) as (db, _):
            registered = registered_launch(db, trust, key)
            probe = _probe_record(db, state, key)
        require(registered is not None, "missing registered launch")
        balance, refs = receipts.checked_settlement(
            records / adapter, trust, key, state["assignment"], handoff=candidate.pop("handoff"),
            registered_launch=registered, probe=probe)
        consumed.extend(refs.values())
        candidate["proof"] = dict(balance=balance)
    return advance(trust, state, report, consumed)


def entrant(state, index):
    """Project one committed contender onto the identical cohort draw."""
    require(state["lock"]["build"] == sponsor.build_digest(), "different discovery build")
    plan = state["plan"]
    entry = plan["entries"][index]
    single = dict(plan, entries=[entry], sealed=[plan["sealed"][index]])
    return dict(cohort=canonical(state), plan=single, finalist=entry["adapter"], assignment=state["assignment"],
                baseline=state["lock"]["baseline"],
                reservation=state["admissions"][entry["adapter"]][receipts.RESERVE_HASH])


def _launch_record(db, trust, reservation):
    """Recheck the signed observation on every use, including after cancellation."""
    require(type(reservation) is str and reservation.startswith("sha256:"), "invalid reservation")
    digest(reservation[7:])
    row = db.execute("SELECT digest,record FROM champion_launches WHERE reservation=?",
                     (reservation,)).fetchone()
    if row is None:
        return None
    record = _json(row[1])
    doc = record["certificate"]
    verify(doc, LAUNCH_HASH, custody.PROOF_HASH, trust)
    require(canonical(record) == row[0] and doc["reservation"] == reservation
            and all(record["launch"][k] == v for k, v in doc["launch"].items()), "damaged launch record")
    return record


def registered_launch(db, trust, reservation):
    record = _launch_record(db, trust, reservation)
    return canonical(record["launch"]) if record is not None else None


def launch_status(trust, reservation):
    with ledger(trust) as (db, _):
        record = _launch_record(db, trust, reservation)
        require(record is not None, "no registered launch")
        return record


def launch_scope(state, reservation):
    if state["stage"] == "discovery":
        indexes = [i for i, entry in enumerate(state["plan"]["entries"])
                   if state["admissions"][entry["adapter"]][receipts.RESERVE_HASH] == reservation]
        require(len(indexes) == 1, "reservation not in active discovery")
        return entrant(state, indexes[0])
    require(state["stage"] == "confirmation" and state["reservation"] == reservation,
            "reservation not in active confirmation")
    require(state["build"] == sponsor.build_digest(), "different confirmation build")
    return state


def _check_worker_windows(db, trust, state, launch):
    """Check the active discovery reservations, including simultaneous requests."""
    if state["stage"] != "discovery" or "worker" not in launch:
        return
    launches = [launch]
    for grant in state["admissions"].values():
        record = _launch_record(db, trust, grant[receipts.RESERVE_HASH])
        if record is not None:
            launches.append(record["launch"])
    sponsor.exclusive_windows((row["worker"]["device"], row["issued"], row["worker"]["expires"])
                              for row in launches)


def launch_body(db, trust, state, reserve, launch, folder):
    key = reserve[receipts.RESERVE_HASH]
    scope = launch_scope(state, key)
    require(reserve["protocol"] == scope["plan"]["protocol"] and
            reserve["cases"] == len(scope["plan"]["cases"]) and
            reserve["hotkey"] == scope["plan"]["entries"][0]["hotkey"], "wrong launch funding scope")
    require(receipts.active(reserve), "inactive funding")
    access.verify_launch(launch, state["assignment"])
    require(reserve["issued"] <= launch["issued"] < reserve["expires"], "launch outside funding window")
    originals = receipts.worker_evidence(folder, reserve, launch, scope["baseline"]["hardware"])
    _check_worker_windows(db, trust, state, launch)
    access.fresh_launch(launch, time.time())
    return dict(head=canonical(scope), reservation=key, launch=launch, limits=scope["baseline"]["limits"]), originals


def launch_request(trust, folder, observation):
    """Prepare a custody observation for independent signing before registration."""
    with ledger(trust) as (db, state):
        reserve = receipts.reservation(folder, trust)
        require(registered_launch(db, trust, reserve[receipts.RESERVE_HASH]) is None, "launch already registered")
        body, _ = launch_body(db, trust, state, reserve, observation, folder)
        return sponsor.unsigned(body, LAUNCH_HASH)


def launch(trust, folder, observation):
    """Register exactly one custody-signed launch before handing work to a worker."""
    fields(observation, "head reservation launch limits " + LAUNCH_HASH + " signature")
    verify(observation, LAUNCH_HASH, custody.PROOF_HASH, trust)
    with ledger(trust) as (db, state):
        reserve = receipts.reservation(folder, trust)
        key = reserve[receipts.RESERVE_HASH]
        require(registered_launch(db, trust, key) is None, "launch already registered")
        body, originals = launch_body(db, trust, state, reserve, observation["launch"], folder)
        require(canonical({k: observation[k] for k in body}) == canonical(body), "wrong launch scope")
        funding.consume(db, key, originals)
        # A pre-signed capture cannot know this reservation's registration nonce.
        bound = dict(observation["launch"], registration=secrets.token_hex(32), registered=int(time.time()))
        record = dict(certificate=observation, launch=bound)
        db.execute("INSERT INTO champion_launches VALUES (?,?,?)",
                   (key, canonical(record), json.dumps(record)))
        return record


def _active_launch(db, trust, grant, *, lease=None):
    record = _launch_record(db, trust, grant[receipts.RESERVE_HASH])
    require(record is not None, "missing registered launch")
    access.fresh_launch(record["launch"], time.time())
    require(receipts.active(grant), "inactive funding")
    if lease is not None:
        needed = receipts.coverage(grant)
        require(lease["quote_micros"] == needed["required_micros"]
                and lease["issued"] <= time.time() < lease["expires"] - needed["required_seconds"],
                "insufficient probe lease")
    return record["launch"]


def _probe_key(reservation):
    return canonical(["glimmer-registered-probe-v1", reservation])


def _probe_record(db, state, key):
    if state["stage"] != "discovery" or state["lock"]["mode"] != "action_probe":
        return None
    row = db.execute("SELECT owner FROM used WHERE ref=?", (_probe_key(key),)).fetchone()
    return dict(plan=canonical(state["plan"]), issued=row[0] if row else None)


@contextmanager
def probe_issuance(trust, work, proof):
    """Serialize each private handoff against cancellation and other issuers."""
    require("champion" in trust, "missing champion ledger for probe launch")
    with ledger(trust) as (db, state):
        require(state["stage"] == "discovery" and state["lock"]["mode"] == "action_probe"
                and state["lock"]["build"] == sponsor.build_digest()
                and canonical(state["plan"]) == trust["plan"], "wrong action probe round")
        index = state["offers"].index(work["offer"])
        adapter = state["plan"]["entries"][index]["adapter"]
        require(adapter == work["models"]["adapter"], "wrong probe adapter")
        grant = state["admissions"][adapter]
        sponsor.check_admission(work, grant)
        launch = _active_launch(db, trust, grant, lease=work["lease"])
        require(proof.get("probe_launch") == access.probe_launch(launch)
                and proof["verified"] >= launch["registered"], "wrong registered launch")
        key = grant[receipts.RESERVE_HASH]
        funding.consume(db, proof[custody.PROOF_HASH], [
            _probe_key(key), work["lease"]["custody"], canonical(proof["session"]["hash"]),
            canonical(proof["recipient"])])
    # Commit before exposing a signable file. Reacquire the same writer lock
    # to exclude a concurrent cancellation throughout export. Never retry an
    # interrupted export as a new issue, even if no file survived.
    with ledger(trust) as (db, current):
        require(canonical(current) == canonical(state)
                and _probe_record(db, current, key)["issued"] == proof[custody.PROOF_HASH],
                "probe cancelled or issuance changed")
        _active_launch(db, trust, grant, lease=work["lease"])
        custody.fresh(proof, time.time())
        yield


def inspect_workflows(trust, directory, inspect, *, complete):
    """Apply the same cohort checks before signatures and during signed inspection."""
    with ledger(trust) as (db, state):
        discovery = state["stage"] == "discovery"
        if discovery:
            require(state["lock"]["mode"] == "workflows", "wrong discovery mode")
            keys = [state["admissions"][entry["adapter"]][receipts.RESERVE_HASH]
                    for entry in state["plan"]["entries"]]
        else:
            require(state["stage"] == "confirmation", "no open workflow")
            keys = [state["reservation"]]
        records = {key: _launch_record(db, trust, key) for key in keys}
        require(any(records.values()) and (not complete or all(records.values())), "missing registered launch")

    # Release the writer lock while reading the private archives.
    receipts.baseline_originals(directory, (state["lock"] if discovery else state)["baseline"])
    checks, windows, refs, grades, drafts = [], [], [], {}, {}
    for key, record in records.items():
        if record is None:
            continue
        scope = launch_scope(state, key)
        folder = directory / scope["finalist"] if discovery else directory
        summary, window, evidence = inspect(
            scope, folder, trust, record["launch"], grades, drafts)
        checks.append(summary)
        windows.append(window)
        refs.extend(evidence)
    sponsor.exclusive_windows(windows)
    require(len(set(refs)) == len(refs), "reused evidence")
    with ledger(trust) as (db, live):
        require(canonical(live) == canonical(state) and
                all(_launch_record(db, trust, key) == records[key] for key in keys), "round already advanced")
        for offset in range(0, len(refs), 500):
            batch = refs[offset:offset + 500]
            bindings = ",".join("?" for _ in batch)
            require(not db.execute(f"SELECT 1 FROM used WHERE ref IN ({bindings}) LIMIT 1", batch).fetchone(),
                    "reused evidence")
    return checks, len(keys) - len(checks)


def check_captures(trust, directory):
    """Replay every registered workflow without recording a score or a release."""
    checks, missing = inspect_workflows(trust, directory, receipts.inspect_captures, complete=False)
    return dict(**HOLD, stage="captures_only", checks=checks, unregistered=missing)


def compare(trust, directory):
    """Screen full sales workflows with the same signed format used for confirmation."""
    state = status(trust)
    require(state["stage"] == "discovery", "no open discovery")
    require(state["lock"]["mode"] == "workflows", "wrong discovery mode")
    require(state["lock"]["build"] == sponsor.build_digest(), "different discovery build")
    plan = state["plan"]
    receipts.baseline_originals(directory, state["lock"]["baseline"])
    reports, consumed, windows, grades, drafts = [], [], [], {}, {}
    for index, entry in enumerate(plan["entries"]):
        single = entrant(state, index)
        folder = directory / entry["adapter"]
        passes, proof, refs, attempts = receipts.reconstruct(
            single, folder, trust, cohort_grades=grades, passed_drafts=drafts)
        with ledger(trust) as (db, _):
            registered = registered_launch(db, trust, single["reservation"])
        require(registered is not None and proof["launch"] == registered, "wrong registered launch")
        result = confirmation.discover(single["plan"], passes, canonical(single["plan"]),
                                       cohort=len(plan["entries"]), limits=single["baseline"]["limits"])
        windows.append((proof["device"], proof["started"], proof["finished"]))
        consumed.extend(refs)
        consumed.extend(attempts)
        reports.append(dict(result, proof=proof))
    sponsor.exclusive_windows(windows)
    report = results.shortlist(canonical(plan), reports)
    return advance(trust, state, report, consumed)


def advance(trust, state, report, consumed):
    plan, lock = state["plan"], state["lock"]
    keys = ("adapter", "disposition", "signals", "worst_net_gain", "sum_net_gain", "worst_route_gain",
            "savings_bps", "vetoes", "proof", "holm_p", "paired_spikes")
    standings = [{k: r[k] for k in keys if k in r} for r in report["results"]]
    with ledger(trust) as (db, live):
        require(canonical(live) == canonical(state), "round already advanced")
        funding.consume(db, canonical(state), consumed)
        if not report["review"]:
            return append(db, live, "retained", report=canonical(report), standings=standings,
                          reason="tie" if report["tied"] else "no_qualifier")
        finalist = report["review"]
        candidate, = [r for r in report["results"] if r["adapter"] == finalist]
        require(candidate["disposition"] == "independent_review" and candidate["signals"],
                "unqualified finalist")
        i, = [i for i, row in enumerate(plan["entries"]) if row["adapter"] == finalist]
        # Nomination does not disclose or retire any holdout case.
        single = dict(plan, cases={}, entries=[plan["entries"][i]], sealed=[plan["sealed"][i]])
        return append(db, live, "nominated", plan=single, build=lock["build"],
                      pool=lock["confirmation"], offer=state["offers"][i], baseline=lock["baseline"],
                      payer_id=state["admissions"][finalist]["payer_id"],
                      owners=state["assignment"]["owners"],
                      report=canonical(report), standings=standings, finalist=finalist, signals=candidate["signals"])


def confirm_draw(trust, pool, folder):
    """The finalist signs the separate confirmation cap before any holdout is exposed."""
    with ledger(trust) as (db, state):
        require(state["stage"] == "nominated", "no pending finalist")
        require(state["build"] == sponsor.build_digest(), "different confirmation build")
        count = trust["champion"]["families"]
        head = canonical(state)
        grant = receipts.admit(db, folder, trust, state["offer"], head,
                               state["plan"]["protocol"], "confirmation", count * 6,
                               state["baseline"]["limits"], mode="workflows")
        require(grant["payer_id"] == state["payer_id"], "changed funding account")
        receipts.baseline_originals(folder, state["baseline"])
        assigned = access.verify(_json(read_regular_file(folder / "assignment.json")), trust, "confirmation",
                                 head, [state["offer"]], prior_owners=state["owners"])
        require(receipts.active(grant), "inactive funding")
        seed, cases = sample(db, pool, state["pool"], count, head)
        fresh = dict(state["plan"], cases=cases)
        validate_plan(fresh, canonical(fresh))
        return append(db, state, "confirmation", seed=seed, plan=fresh, build=state["build"],
                      assignment=assigned, reservation=grant[receipts.RESERVE_HASH], finalist=state["finalist"],
                      signals=state["signals"], standings=state["standings"], baseline=state["baseline"])


def _confirmation(state, folder, trust):
    """Replay the original ledgers, captures, grades and billing before either review."""
    require(state["stage"] == "confirmation", "no open confirmation")
    require(state["build"] == sponsor.build_digest(), "different confirmation build")
    receipts.baseline_originals(folder, state["baseline"])
    passes, proof, refs, attempts = receipts.reconstruct(state, folder, trust)
    with ledger(trust) as (db, _):
        registered = registered_launch(db, trust, state["reservation"])
    require(registered is not None and proof["launch"] == registered, "wrong registered launch")
    result = confirmation.confirm(state["plan"], passes, canonical(state["plan"]),
                                  limits=state["baseline"]["limits"])
    claims = sorted(set(state["signals"]).intersection(result["signals"]))
    body = dict(scope=RULES, previous=canonical(state), proof=proof, result=result, claims=claims)
    return body, refs, attempts


def audit_request(state, folder, trust, destination):
    """Only blind, paired evidence may leave the controller for independent review."""
    body, _, _ = _confirmation(state, folder, trust)
    return audit.export(state, body, folder, trust, destination)


def review_request(state, folder, trust):
    """Both the review request and final replay require independent evidence of a win."""
    body, refs, attempts = _confirmation(state, folder, trust)
    receipt, agrees = None, True
    if body["claims"]:
        scope, expected = audit.collect(state, body, folder, trust)
        receipt, agrees = audit.verify(folder, trust, scope, expected)
        body["proof"]["audit"] = receipt
    # Pin the first complete signed return, including a disagreement. Replaying
    # the same decision is idempotent. A second ballot cannot erase a veto.
    key = canonical([receipts.AUDIT_HASH, body["previous"]])
    with ledger(trust) as (db, live):
        require(canonical(live) == body["previous"], "round already advanced")
        prior = db.execute("SELECT owner FROM used WHERE ref=?", (key,)).fetchone()
        if prior:
            require(prior[0] == receipt, "changed independent audit")
        elif receipt:
            funding.consume(db, receipt, [key, canonical(receipt)])
    require(agrees, "independent audit disagrees with grades")
    return sponsor.unsigned(body, REVIEW_HASH), refs, attempts


def finish(trust, folder, review):
    """Bad or unverified evidence never changes the champion or closes a round."""
    state = status(trust)
    verify(review, REVIEW_HASH, sponsor.RETURN_HASH, trust)
    expected, refs, attempts = review_request(state, folder, trust)
    require(review[REVIEW_HASH] == expected[REVIEW_HASH], "review disagrees with evidence")
    with ledger(trust) as (db, live):
        require(canonical(live) == canonical(state), "round already advanced")
        funding.consume(db, review[REVIEW_HASH], refs)
        funding.consume(db, review[REVIEW_HASH], attempts)
        winner = state["finalist"] if expected["claims"] else None
        return append(db, live, "replaced" if winner else "retained", winner=winner,
                      incumbent=state["champion"], finalist=state["finalist"],
                      claims=expected["claims"], review=review)


def cancel(trust, stop, records=None):
    """Close only after the last outstanding prepaid stage is reconciled."""
    fields(stop, "previous incident " + STOP_HASH + " signature")
    verify(stop, STOP_HASH, sponsor.LEASE_HASH, trust)
    with ledger(trust) as (db, state):
        require(state["stage"] in ("discovery", "nominated", "confirmation") and stop["previous"] == canonical(state),
                "wrong cancellation")
        digest(stop["incident"])
        # Nomination has no open hold. Discovery already settled before nomination,
        # and no holdout is drawn until its own reservation is admitted.
        if state["stage"] == "discovery":
            outstanding = {k: v[receipts.RESERVE_HASH] for k, v in state["admissions"].items()}
        elif state["stage"] == "confirmation":
            outstanding = {state["finalist"]: state["reservation"]}
        else:
            outstanding = {}
        require(not outstanding or records is not None, "missing settlement records")
        bills = {}
        for adapter, key in outstanding.items():
            folder = records / adapter if state["stage"] == "discovery" else records
            scope = launch_scope(state, key)
            bills[adapter], refs = receipts.checked_settlement(
                folder, trust, key, state["assignment"], cancelled=True, state=scope, probe=_probe_record(db, state, key),
                registered_launch=registered_launch(db, trust, key))
            funding.consume(db, stop[STOP_HASH], refs.values())
        return append(db, state, "cancelled", stop=stop, settlements=bills)


STATEMENT_HASH = "glimmer_miner_outcome_hash"


def statement(trust, offer, closure):
    """Only a closed round can produce a redacted, per-offer result, including after a restart."""
    with ledger(trust) as (db, _):
        def event(key):
            found = db.execute("SELECT record FROM champion_events WHERE digest=?", (digest(key),)).fetchone()
            require(found, "unknown event")
            doc = json.loads(found[0])
            require(canonical(doc) == key, "damaged event")
            return doc

        closed = event(closure)
        require(closed["stage"] in ("retained", "replaced", "cancelled"), "round still open")
        trail = []
        discovery = closed
        for _ in range(3):
            trail.append(discovery)
            discovery = event(discovery["previous"])
            if discovery["stage"] == "discovery":
                break
        require(discovery["stage"] == "discovery" and discovery["round"] == closed["round"],
                "wrong discovery round")
        plan = discovery["plan"]
        owner = sponsor.verify_offer(plan["protocol"], offer)
        require(offer in discovery["offers"], "other offer")
        entry, = [item for item in plan["entries"] if item["hotkey"] == owner]
        adapter = entry["adapter"]
        finalist = closed.get("finalist") == adapter
        balances = []
        for record in reversed(trail):
            for row in record.get("standings", []):
                if row["adapter"] == adapter and record["stage"] != "confirmation":
                    balances.append(row["proof"]["balance"])
            if adapter in record.get("settlements", {}):
                balances.append(record["settlements"][adapter])
        if finalist:
            balances.append(closed["review"]["proof"]["balance"])
        if closed["stage"] == "cancelled":
            result = "cancelled"
        elif finalist:
            result = "champion" if closed["stage"] == "replaced" else "not_confirmed"
        else:
            result = closed.get("reason", "not_nominated")
            if result == "tie" and adapter not in results.leaders(closed["standings"]):
                result = "not_nominated"
        # No rubric, examples, scores, other identities or development signals.
        return sponsor.unsigned(dict(**HOLD, round=closed["round"], closure=closure, offer=canonical(offer),
                                     protocol=plan["protocol"], outcome=result, balances=balances,
                                     limits=discovery["lock"]["baseline"]["limits"],
                                     claims=closed["claims"] if result == "champion" else []), STATEMENT_HASH)


def verify_statement(doc, offer, key, pin):
    from lab_arena.signing import load_public_key_from_document, verify_document_signature

    fields(doc, " ".join(HOLD) + " round closure offer protocol outcome balances claims limits "
           + STATEMENT_HASH + " signature")
    confirmation.check_limits(doc["limits"])
    verify_document_signature(doc, hash_field=STATEMENT_HASH, public_key_der=load_public_key_from_document(key),
                              expected_public_key_hash=pin)
    sponsor.verify_offer(doc["protocol"], offer)
    require(canonical({k: doc[k] for k in HOLD}) == canonical(HOLD) and doc["offer"] == canonical(offer),
            "unrelated statement")
    require(type(doc["round"]) is int and doc["round"] > 0 and digest(doc["closure"]) and
            doc["outcome"] in ("cancelled", "champion", "not_confirmed", "not_nominated", "tie", "no_qualifier")
            and type(doc["claims"]) is list and all(k in confirmation.CLAIMS for k in doc["claims"])
            and (doc["outcome"] == "champion") == bool(doc["claims"]), "invalid outcome")
    balances = doc["balances"]
    require(type(balances) is list and len(balances) in (1, 2), "invalid balances")
    for line, stage in zip(balances, ("discovery", "confirmation")):
        fields(line, "stage quote_sha256 prepaid_micros billed_micros refunded_micros")
        require(line["stage"] == stage and digest(line["quote_sha256"])
                and funding.amount(line["prepaid_micros"], 1)
                == funding.amount(line["billed_micros"]) + funding.amount(line["refunded_micros"]),
                "invalid balance")
    require(doc["outcome"] == "cancelled" or
            (len(balances) == 2) == (doc["outcome"] in ("champion", "not_confirmed")), "wrong stages")
    return {key: doc[key] for key in ("round", "closure", "outcome", "claims", "balances", "limits")}


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="command", required=True)

    def command(name, *paths):
        parser = commands.add_parser(name)
        for key in (*paths, "out"):
            parser.add_argument(key, type=str if key in ("adapter", "reservation") else Path)
        return parser

    command("status")
    command("statement", "offer", "closed")
    command("lock", "slate", "pool", "holdout", "records").add_argument(
        "--mode", choices=("workflows", "action_probe"), default="workflows")
    command("discovery-quote", "slate", "lock", "records", "offer", "funds")
    command("confirmation-quote", "records", "offer", "funds")
    command("draw", "slate", "pool", "holdout", "lock", "records")
    command("entrant", "adapter")
    command("launch-request", "folder", "observation")
    command("launch", "folder", "signed")
    command("launch-status", "reservation")
    command("prepare-readings", "folder", "queue")
    command("assemble-captures", "folder", "staging")
    command("check-captures", "folder")
    command("compare", "directory")
    command("confirm-draw", "pool", "folder")
    command("nominate", "bundle", "directory", "spool", "assets", "records")
    command("audit", "folder")
    command("review", "folder")
    command("finish", "folder", "signed")
    command("cancel", "stop").add_argument("--records", type=Path)
    args = cli.parse_args(argv)
    trust = read(shadow.TRUST)

    def load(path):
        return _json(read_regular_file(path))

    if args.command == "status":
        result = status(trust)
    elif args.command == "statement":
        result = statement(trust, load(args.offer), canonical(load(args.closed)))
    elif args.command == "lock":
        with ledger(trust) as (db, state):
            result = request(db, state, trust, load(args.slate), load(args.pool), load(args.holdout),
                             args.records, args.mode, assets=args.slate.parent)
    elif args.command in ("discovery-quote", "confirmation-quote"):
        context = dict(slate=load(args.slate), lock=load(args.lock)) if args.command == "discovery-quote" else {}
        result = quote(trust, load(args.offer), load(args.funds), records=args.records, **context)
    elif args.command == "draw":
        result = begin(trust, load(args.slate), load(args.pool), load(args.holdout), load(args.lock),
                       args.records, assets=args.slate.parent)
    elif args.command == "entrant":
        with ledger(trust) as (db, state):
            require(state["stage"] == "discovery" and state["lock"]["mode"] == "workflows",
                    "no workflow discovery")
            index = [e["adapter"] for e in state["plan"]["entries"]].index(digest(args.adapter))
            result = entrant(state, index)
            _active_launch(db, trust, state["admissions"][args.adapter])
    elif args.command == "launch-request":
        result = launch_request(trust, args.folder, load(args.observation))
    elif args.command == "launch":
        result = launch(trust, args.folder, load(args.signed))
    elif args.command == "launch-status":
        result = launch_status(trust, args.reservation)
    elif args.command in ("prepare-readings", "assemble-captures"):
        from . import recording

        if args.command == "prepare-readings":
            result = recording.prepare(trust, args.folder, args.queue)
        else:
            result = recording.assemble(trust, args.folder, args.staging)
    elif args.command == "check-captures":
        result = check_captures(trust, args.folder)
    elif args.command == "compare":
        result = compare(trust, args.directory)
    elif args.command == "confirm-draw":
        result = confirm_draw(trust, load(args.pool), args.folder)
    elif args.command == "nominate":
        result = nominate(trust, load(args.bundle), args.directory, args.spool, args.assets, args.records)
    elif args.command == "audit":
        pin = audit_request(status(trust), args.folder, trust, args.out)
        print(json.dumps(dict(**HOLD, stage="unsigned", digest=pin)))
        return
    elif args.command == "review":
        result, _, _ = review_request(status(trust), args.folder, trust)
    elif args.command == "finish":
        result = finish(trust, args.folder, load(args.signed))
    else:
        result = cancel(trust, load(args.stop), args.records)
    # A failed export can be recovered with status. Never redraw on recovery.
    write(args.out, result)
    print(json.dumps(dict(**HOLD, stage=result.get("stage", "unsigned"), digest=canonical(result))))


if __name__ == "__main__":
    main()
