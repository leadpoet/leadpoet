"""Keep the live API, collector and export reader on the verified release during selection."""
import argparse
from contextlib import contextmanager
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
from threading import Thread

from scripts.collection_scorecard import _COLLECTION, _check_export_readers

OFFERS = _COLLECTION / "pilot/paid/offers"
INPUTS = _COLLECTION / "pilot/paid/experiment-inputs"
CONFIG = Path("/home/ec2-user/.config/leadpoet")
PYTHON = "/home/ec2-user/venv311/bin/python3"


class DeploymentInProgress(ValueError):
    """A gateway or reader deployment has the exclusive lock."""


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def _batches(ids):
    ids = tuple(sorted(ids))
    _check(ids and len(set(ids)) == len(ids) and all(re.fullmatch("pool-[a-f0-9]{64}", b) for b in ids),
           "Invalid readiness scope")
    return ids


def _live_release():
    """Use the actual ingress slot, never a Git checkout or passive candidate."""
    from scripts.arena_ingress_config import render, slot_ports

    state = json.loads(subprocess.check_output(
        ["sudo", "-n", "cat", "/etc/caddy/arena-ingress-state.json"], timeout=10))
    slot, sha = state["slot"], state["sha"]
    _check(state["mode"] == "dual" and state["backend"] == "ready"
           and type(slot) is int and slot in (0, 1) and re.fullmatch("[0-9a-f]{40}", sha),
           "No ready Arena slot")
    expected = render(arena_edge_port=slot_ports(slot)[1], backend="ready", direct=True)
    _check(Path("/etc/caddy/Caddyfile").read_bytes() == expected.encode(), "Ingress config drift")
    build = json.loads(subprocess.check_output([
        "curl", "-fsS", "--max-time", "15", "--resolve", "gateway.subnet71.com:443:127.0.0.1",
        "https://gateway.subnet71.com/build-info"], timeout=20))
    _check(build["git_commit"] == sha, "Gateway build differs from active slot")
    return CONFIG / "arena-runtime" / f"slot{slot}-{sha}", sha


def _check_api(archive, expected):
    # Import from the serving archive alone. Only hashes and public identifiers
    # cross the checkout boundary, never prompts, private answers or credentials.
    code = """
import json, os, sys
from pathlib import Path
sys.path.insert(0, os.getcwd())
from lab_arena import collection_base_skills as skills, collection_vault as vault
for module in (skills, vault):
    if Path(module.__file__).resolve() != Path.cwd() / "lab_arena" / (module.__name__.split(".")[-1] + ".py"):
        raise ValueError("Arena code loaded from outside the serving release")
for batch, scenario, model, wire, schema in json.load(sys.stdin):
    roster, match = vault._base_skill_request(skills.ROSTERS, model, wire)
    if roster.batch_id() != batch or match != (scenario, schema):
        raise ValueError("unrecognized wire")
print("ready")
"""
    result = subprocess.run([PYTHON, "-I", "-B", "-c", code], cwd=archive,
                            input=json.dumps(expected), text=True, capture_output=True,
                            env={"PATH": os.defpath}, timeout=30)
    _check(result.returncode == 0 and result.stdout.strip() == "ready", "Active Arena API lacks the exact roster")


def _rosters(ids):
    from lab_arena.collection_base_skills import ROSTERS

    catalog = {r.batch_id(): r for r in ROSTERS}
    for batch in _batches(ids):
        _check(batch in catalog, "Unknown collector roster")
        yield catalog[batch]


def _wires(rosters):
    return sorted([r.batch_id(), r.scenario_for(i), r.MODEL, h, r.schema_for(i)]
                  for r in rosters for i, h in enumerate(r.slot_hashes()))


def _check_reservations(roster, rows):
    """Use the broker's full request bound before staging or spending a slot."""
    from lab_arena import broker, collection_prices

    model = roster.MODEL
    # Ranked text requests prohibit search and separately billed reasoning.
    rates = dict.fromkeys(broker.PRICED_COMPONENTS, "0")
    rates.update(collection_prices.ranked_reservation_rates(model, roster.ROUTES[model]))
    table = {"models": {model: rates}}
    for slot, row in enumerate(rows):
        body = roster.request_for(row)
        reserve = broker.max_openrouter_cost_microusd(table, model, body, max_output_tokens=body["max_tokens"])
        _check(reserve <= roster.CAP_MICROUSD,
               f"{roster.prefix} slot {slot} reservation exceeds the frozen cap "
               f"({reserve} > {roster.CAP_MICROUSD} SN71 provider micro-USD)")


def _sales_commitments(ids):
    from lab_arena.collection_sales_index import BATCHES
    from lab_arena.collection_sales_recovery_index import BATCHES as first_turn, HISTORY_BATCHES
    recoveries = first_turn | HISTORY_BATCHES
    if set(ids).intersection(recoveries):
        _check(set(ids) <= recoveries.keys(), "Check linked recovery separately")
        return [(b, slot) for b in sorted(ids) for slot in range(recoveries[b])]
    if not set(ids).intersection(BATCHES):
        return None
    _check(set(ids) <= BATCHES.keys(), "Check Sales 1000 separately from fixed rosters")
    return [(b, slot) for b in sorted(ids) for slot in range(BATCHES[b])]


def _readiness_scope(ids):
    """Verify both routing waves together. Selection still covers only the requested windows."""
    from lab_arena import collection_sales_studies as studies

    ids = _batches(ids)
    routing = {batch for name in studies.OPUS_ROUTING
               for batch in studies.STUDIES.get(name, {}).get("batches", {})}
    if not routing.intersection(ids):
        return ids
    _check(set(ids) <= routing and len(routing) == len(studies.OPUS_ROUTING)
           and {studies.OPUS_RETENTION_BATCHES.get(b) for b in routing} == set(studies.OPUS_ROUTING),
           "Check the complete approved Opus routing roster separately")
    return _batches(routing)


def _opus_inputs(ids):
    """Single public commitment. Each installed study independently verifies its own private wires."""
    from lab_arena import collection_sales_workflows as sales, ranked_campaign

    names = [n for n in sales.OPUS_COMPARISONS if n in sales.STUDIES
             and set(ids).intersection(sales.STUDIES[n]["batches"])]
    if not names:
        return None
    _check(len({sales.OPUS_COMPARISONS[n][0] for n in names}) == 1
           and set(ids) == {b for n in names for b in sales.STUDIES[n]["batches"]},
           "Check one Opus card at a time")
    return ranked_campaign.digest({
        n: dict(registration=sales.STUDIES[n],
                scopes=sorted(summary["scope_sha256"] for _, _, _, summary in sales.opus_plan(n)))
        for n in names})


def _opus_broker_sha256(ids, *, archive=None, revision=None):
    """Bind the receipt verifier in the collector to the active slot and the operator's release."""
    from lab_arena import collection_sales_studies as studies, ranked_campaign

    if not any(studies.prospective_opus_batch(batch, ranked_campaign.OPUS_56) for batch in ids):
        return None
    from lab_arena import collection_broker
    relative = "lab_arena/collection_broker.py"
    root = Path(__file__).resolve().parents[1]
    source = root / relative
    _check(Path(collection_broker.__file__) == source and source.is_file() and source.resolve() == source,
           "Unexpected Opus broker import")
    if revision is not None:
        # Use the committed bytes on the operator, even on a clean CRLF checkout.
        _check(not subprocess.check_output(["git", "diff", "--name-only", revision, "--", relative], cwd=root),
               "Operator edits invalidate the Opus broker proof")
        return sha256(subprocess.check_output(["git", "show", f"{revision}:{relative}"], cwd=root)).hexdigest()
    code = source.read_bytes()
    served = archive / relative
    _check(served.is_file() and not served.is_symlink() and served.read_bytes() == code,
           "Opus broker source drift")
    return sha256(code).hexdigest()


def _check_opus_order(routing, openings):
    """Overflow batches continue the successful original ordering within a depth."""
    seen, last = set(), {}
    for name in sorted(openings, key=routing.get):
        depth, _, _ = routing[name]
        hashes = openings[name]
        _check(len(set(hashes)) == len(hashes) and seen.isdisjoint(hashes)
               and (depth not in last or last[depth] < hashes[0]), "Opus workflow order changed")
        seen.update(hashes)
        last[depth] = hashes[-1]



def _probe_sales(ids, expected, staged):
    from lab_arena import broker, collection_prices, collection_sales_workflows as sales, ranked_campaign
    from lab_arena.collection_experiment import load_experiment

    from lab_arena.collection_sales_recovery_index import BATCHES as first_turn, HISTORY_BATCHES, REVIEWED_PLAN_SHA256
    recoveries = first_turn | HISTORY_BATCHES

    linked = bool(set(ids).intersection(recoveries))
    if linked:
        from lab_arena.collection_sales_recovery_runtime import load_held_recovery
        context = load_held_recovery(INPUTS / "sales-recovery32", reviewed_plan_sha256=REVIEWED_PLAN_SHA256)
        studies = dict.fromkeys(ids, context.study)
        manifests = {spec.batch_id: spec.raw for spec in (*context.offers, *context.history_offers)}
        if set(ids).intersection(HISTORY_BATCHES):
            from lab_arena.collection_sales_recovery import build_recovery_request
            from lab_arena.service import S3ObjectStore
            from scripts.lab_arena_restart_claim_guard import _read_scoped_environment
            env = _read_scoped_environment(CONFIG / "gateway.env")
            objects = S3ObjectStore(env["LAB_ARENA_BUCKET"], prefix=env.get("LAB_ARENA_OBJECT_PREFIX", ""))
            history = {(r["recovery_batch_id"], r["recovery_slot"]): r
                       for r in context.plan["rows"] if r["prior_turns"] > 0}
        _check(set(ids) <= manifests.keys(), "Recovery offer unavailable")
    else:
        # Matched studies may open together. Everything else is one arm, and `arm_of` refuses any other mix.
        parts = [part for pins in sales.STUDIES.values() if (part := set(ids) & pins["batches"].keys())]
        parts = parts if set().union(*parts) == set(ids) else [set(ids)]
        studies, manifests = {}, {}
        for part in parts:
            study = sales.installed(INPUTS, sales.arm_of(part))
            studies.update(dict.fromkeys(part, study))
            manifests |= {"pool-" + ranked_campaign.digest(m): m for m in study.manifests()}
    exports = []
    checked = []
    opus_pin = _opus_inputs(ids)
    routed = {}
    for batch in sorted(ids):
        raw = json.loads((OFFERS / (batch + ".json")).read_bytes()) if staged else manifests[batch]
        _check(load_experiment(raw, "").batch_id == batch and raw == manifests[batch], "Sales offer drift")
        exports.append((raw, batch))
        study = studies[batch]
        requests = []
        model, = raw["routes"]
        rates = dict.fromkeys(broker.PRICED_COMPONENTS, "0")
        rates.update(collection_prices.ranked_reservation_rates(model, raw["routes"][model]))
        for slot, row in enumerate(raw["cases"]):
            key = row["parent_assignment"] if linked else row["assignment"]
            job = dict(study._slots[key], reward_rate_bps=13000)
            turn = raw["first_turn"] if linked else 0
            if batch in HISTORY_BATCHES:
                prior = history[batch, slot]
                _check(turn == prior["prior_turns"] and key == prior["parent_assignment"], "Parent drift")
                first = build_recovery_request(
                    study, prior, identity=context._identity, history_bound_continuation=True,
                    **context.history_parent_context(prior, objects),
                )["body"]
            else:
                _check(turn == 0, "Unregistered history continuation")
                first = study.next_body(key, wave=raw["wave"], job=job, exchanges=[], identity=None)
            if opus_pin:
                requests.append(ranked_campaign.digest(first))
            if linked:
                _check(job["batch_id"] == row["parent_batch"]
                       and job["slot"] == row["parent_slot"] and job["model"] == model
                       and ranked_campaign.digest(first) == row["request_hash"],
                       "Recovery wire differs from original failed request")
            reserve = broker.max_openrouter_cost_microusd({"models": {model: rates}}, model, first,
                                                         max_output_tokens=first["max_tokens"])
            _check(reserve <= study._arms[model]["per_turn_provider_microusd"][turn], "Sales reservation drift")
            checked.append((batch, slot))
        if opus_pin:
            study.verify_opus(batch, requests)
            if study._study in sales.OPUS_ROUTING:
                routed[study._study] = requests
    _check_opus_order(sales.OPUS_ROUTING, routed)
    _check(checked == expected, "Sales coverage differs")
    _check_export_readers(OFFERS, exports)
    archive, release = _live_release()
    for name in ("collection_vault.py", "collection_sales_workflows.py", "collection_sales_index.py",
                 "collection_sales_studies.py",
                 "collection_prices.py", "ranked_campaign.py", "broker.py"):
        actual = archive / "lab_arena" / name
        _check(actual.is_file() and not actual.is_symlink()
               and actual.read_bytes() == (Path(sales.__file__).parent / name).read_bytes(),
               "Sales gateway source drift")
    proof = dict(batches=sorted(ids), release=release, wires_sha256=ranked_campaign.digest(checked),
                 reservations_checked=len(checked))
    if opus_pin:
        proof["opus_inputs_sha256"] = opus_pin
        if broker_sha := _opus_broker_sha256(ids, archive=archive):
            proof["opus_broker_sha256"] = broker_sha
    return proof


def probe_local(ids, *, staged=True):
    from lab_arena.collection_experiment import load_experiment
    from lab_arena.ranked_campaign import digest

    sales = _sales_commitments(_batches(ids))
    if sales:
        return _probe_sales(ids, sales, staged)
    rosters = list(_rosters(ids))
    exports = []
    checked = 0
    for r in rosters:
        batch = r.batch_id()
        raw = json.loads((OFFERS / (batch + ".json")).read_bytes()) if staged else r.manifest()
        _check(load_experiment(raw, "").batch_id == batch, "Collector manifest drift")
        rows = r.installed(INPUTS)
        _check_reservations(r, rows)
        checked += len(rows)
        exports.append((raw, batch))
    expected = _wires(rosters)
    _check(checked == len(expected), "Incomplete reservation check")
    _check_export_readers(OFFERS, exports)
    archive, release = _live_release()
    _check_api(archive, expected)
    return dict(batches=sorted(ids), release=release, wires_sha256=digest(expected), reservations_checked=checked)


@contextmanager
def host_guard(ids, *, staged=True):
    """The controller and reader deployment both take exclusive locks in this order."""
    import fcntl
    with (CONFIG / "gateway-restart.lock").open("rb") as gateway, (
            _COLLECTION / "watch-runtime-deployment.lock").open("rb") as reader:
        for lock in (gateway, reader):
            # SSH can disconnect while a blocking flock still owns the other lock.
            try:
                fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
            except BlockingIOError:
                raise DeploymentInProgress("Wait for gateway and reader deployment to finish") from None
        yield probe_local(ids, staged=staged)


def _readline(process, timeout, *, allow_eof=False):
    # Windows operator sessions cannot use select on an SSH pipe.
    lines = []
    thread = Thread(target=lambda: lines.append(process.stdout.readline()), daemon=True)
    thread.start()
    thread.join(timeout)
    if allow_eof and not thread.is_alive() and lines == [""]:
        return None  # EOF before any bytes. A blank line is still a response.
    _check(lines and lines[0], "Gateway readiness channel lost or timed out")
    return lines[0].strip()


@contextmanager
def _probe_channel(argv):
    """Reconnect once only after a silent SSH exit, before exposing any guard."""
    for first in (True, False):
        with subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                              text=True, bufsize=1) as process:
            early_eof = False
            try:
                line = _readline(process, 120, allow_eof=first)
                early_eof = line is None
                if not early_eof:
                    yield process, line
                    return
            finally:
                try:
                    # EOF may race process exit. Confirm the exit before closing
                    # stdin in that case. Popen closes the pipe on context exit.
                    if not early_eof:
                        process.stdin.close()
                    status = process.wait(timeout=5)
                except (OSError, subprocess.TimeoutExpired):
                    process.kill()
                    status = None
        _check(status == 255, "Gateway readiness channel lost or timed out")


@contextmanager
def ready_batches(ids):
    """Hold the server-side locks until transaction commit or rollback."""
    from lab_arena.ranked_campaign import digest

    ids = _readiness_scope(ids)
    expected = _sales_commitments(ids) or _wires(_rosters(ids))
    opus_pin = _opus_inputs(ids)
    args = [PYTHON, "-E", "-s", "-B", "-m", "scripts.collection_evaluation_readiness", *ids]
    command = f"cd {_COLLECTION}/pilot/runner && exec {shlex.join(args)}"
    argv = ["ssh", "-T", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes",
            "-o", "ForwardAgent=no", "-o", "ConnectTimeout=25", "leadpoet-gateway-ssm", command]
    with _probe_channel(argv) as (process, line):
        payload = json.loads(line)
        if payload == {"status": "deployment_in_progress"}:
            raise DeploymentInProgress("Wait for gateway and reader deployment to finish")
        _check(payload.get("batches") == list(ids) and re.fullmatch("[a-f0-9]{40}", payload.get("release", ""))
               and payload.get("wires_sha256") == digest(expected)
               and type(payload.get("reservations_checked")) is int
               and payload["reservations_checked"] == len(expected), "Invalid gateway probe")
        _check(payload.get("opus_inputs_sha256") == opus_pin, "Different Opus inputs on the gateway")
        if opus_pin:
            root = Path(__file__).resolve().parents[1]
            revision = subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
            _check(payload["release"] == revision, "Opus gateway release changed")
            _check(payload.get("opus_broker_sha256") == _opus_broker_sha256(ids, revision=revision),
                   "Different Opus broker proof")

        def ensure_live():
            process.stdin.write("ping\n")
            process.stdin.flush()
            _check(_readline(process, 10) == "pong", "Gateway readiness lock lost")
            return payload

        yield ensure_live


if __name__ == "__main__":
    import select
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batches", nargs="+")
    try:
        with host_guard(parser.parse_args().batches) as proof:
            print(json.dumps(proof), flush=True)
            while select.select([sys.stdin], [], [], 60)[0] and sys.stdin.readline() == "ping\n":
                print("pong", flush=True)
    except DeploymentInProgress:
        print(json.dumps({"status": "deployment_in_progress"}), flush=True)
        raise SystemExit(1)
