"""Prepare the private independent-contact v1 registry and eight pilot scope receipts offline.

Use only the in-custody opening record and its independently witnessed byte digest.
This does not register, issue, sign, fund or enable anything. Verify the openings
against the installed tree and the reviewed registry before any release.
"""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import stat

from lab_arena import collection_p_panel_spec as spec
from lab_arena import p_panel_campaign as campaign, p_panel_cases as bank, ranked_campaign as route
from scripts import collection_p_panel as panel, collection_queue_receipts as receipts
from scripts.collection_review import read_file

CARD = "contact-independent-v1"
TASKS = "027adaaaee90b543c5dc8add1ab1cef3884376340d594474ef0e351968f2d7a5"
MANIFEST = "ae5bd8f163e8c4323b6a627344d67819f9d1ef37bda034a27766d4e8818047c9"
# Card 2, independent Windows readback #5380. Never accept operator-supplied pins here.
REGISTRY_SHA256 = "07150384bb3b5a0ccf1139743d2caac24f482bef36f2c07f4ab1dd08f2049ef5"
RECEIPTS_SHA256 = "b45ed09a2b57afbf135de327c61ad1cd8f99d9ea73ba1d20f3a8924c132c92a5"
HASHES = ("task_sha256", "initial_messages_sha256", "action_schema_sha256")
# Use the two surviving serving-screen routes. No fallback or reasoning override.
ARMS = {
    "ci1_sonnet": (route.SONNET, campaign.route(route.SONNET)),
    "ci1_kimi": spec.SERVING_P10_TABLE["serving_kimi_p10_r3"],
    "ci1_pro": spec.SERVING_P10_TABLE["serving_pro_nebius_p10_r3"],
    "ci1_opus": (route.OPUS, campaign.route(route.OPUS)),
}


def candidate(raw, pin):
    if sha256(raw).hexdigest() != pin:
        raise ValueError("opening receipt differs from the reviewed bytes")
    record = json.loads(raw, object_pairs_hook=receipts._unique, parse_constant=receipts._reject_constant)
    base = bank.manifest("clear")
    if base["cases"] or base["tasks_sha256"] or set(ARMS).intersection(spec.ALL_STAGES):
        raise ValueError("reconcile existing registrations before preparing a pilot")
    expected = dict(card=CARD, tasks_sha256=TASKS, manifest_sha256=MANIFEST,
                    harness_commit=bank.CLEAR_HARNESS_COMMIT)
    if (not isinstance(record, dict) or set(record) != set(expected) | {"cases", "pilot_sha256", "pilot_units"}
            or any(record[k] != v for k, v in expected.items())
            or not isinstance(record["cases"], list) or len(record["cases"]) != 264):
        raise ValueError("wrong independent contact opening record")
    selected = _select(record["cases"])
    ids = [row["unit"].partition(":")[2] for row in selected]
    pilot = (json.dumps(ids, separators=(",", ":")) + "\n").encode()
    if (record["pilot_units"] != [row["unit"] for row in selected]
            or sha256(pilot).hexdigest() != record["pilot_sha256"]):
        raise ValueError("pilot differs from the first five per writer and family")
    return dict(base, cases=record["cases"], tasks_sha256={CARD: TASKS}), selected


def _select(rows):
    known = set(bank.by_initial_hash())
    schemas = bank.action_schema_hashes()
    groups = {f"{writer}-{family}": [] for writer in "AB" for family in ("P9", "P10")}
    units = []
    selected = []
    for row in rows:
        if (not isinstance(row, dict) or set(row) != {"unit", "scenario_id", *HASHES}
                or not isinstance(row["unit"], str)
                or not all(isinstance(row[k], str) and re.fullmatch("[0-9a-f]{64}", row[k]) for k in HASHES)
                or row["initial_messages_sha256"] in known or row["action_schema_sha256"] in schemas):
            raise ValueError("invalid or colliding opening")
        known.add(row["initial_messages_sha256"])
        unit = row["unit"]
        card, _, cid = unit.partition(":")
        group = cid.rpartition("-")[0]
        if (card != CARD or group not in groups or not bank.CLEAR_CASE_ID.fullmatch(cid)
                or row["scenario_id"] != bank.scenario_id(unit) or (units and unit <= units[-1])):
            raise ValueError("invalid, duplicate or unordered case")
        units.append(unit)
        groups[group].append(cid)
        if len(groups[group]) <= 5:
            selected.append(row)
    if any(len(group) != 66 for group in groups.values()):
        raise ValueError("unexpected writer/family counts")
    return selected


def _rosters(digest, selected):
    rosters = {}
    for stage, (model, provider) in ARMS.items():
        policy = campaign.provider_policy(model, False, provider)
        if (provider not in campaign.live_routes(model) or policy["only"] != [provider]
                or not policy["zdr"] or policy["allow_fallbacks"] or policy["data_collection"] != "deny"):
            raise ValueError("unavailable or unprotected pilot route")
        cap = spec.FRONTIER_CAPS_MICROUSD.get(model, spec.SOLO_CAP_MICROUSD)
        _, rosters[stage] = spec._freeze(stage, CARD, "audit_pilot", "clear", (model,), {model: provider},
                                         {model: cap}, digest, tuple(row["unit"] for row in selected), selected,
                                         width=1, size=20, cap_for=lambda *_, limit=cap: limit)
    if sum(slot[-1] for roster in rosters.values() for slot in roster.slots) != 19_000_000:
        raise ValueError("unexpected pilot caps")
    return rosters


def _windows(rosters):
    for stage, roster in rosters.items():
        for scope in ("canary", "remainder"):
            yield stage, roster, scope, f"{stage}-{scope}.json"


def _receipt_pin(digest, hashes):
    return sha256("".join([digest, *hashes]).encode("ascii")).hexdigest()


def registration_receipts(folder):
    """Read the witnessed candidate in place. Return only the eight verified byte strings."""
    info = folder.lstat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise ValueError("private candidate directory required")
    raw = read_file(folder / "p_panel_cases_clear.json", maximum=receipts.MAX_BYTES)
    if sha256(raw).hexdigest() != REGISTRY_SHA256:
        raise ValueError("unverified pilot registry")
    registry = bank._checked_clear(json.loads(raw))
    if (registry["tasks_sha256"] != {CARD: TASKS} or len(registry["cases"]) != 264
            or bank.manifest("clear")["cases"] or set(ARMS).intersection(spec.ALL_STAGES)):
        raise ValueError("reconcile clear desk registration")
    selected = _select(registry["cases"])
    windows, hashes = [], []
    for stage, roster, scope, name in _windows(_rosters(REGISTRY_SHA256, selected)):
        _, summary = panel._preview(roster, CARD, stage, 2, scope, None)
        receipt = read_file(folder / name, maximum=receipts.MAX_BYTES)
        digest = sha256(receipt).hexdigest()
        if digest != summary["scope_sha256"]:
            raise ValueError("pilot receipt differs from the native roster")
        hashes.append(digest)
        windows.append(receipt)
    if len(windows) != 8 or _receipt_pin(REGISTRY_SHA256, hashes) != RECEIPTS_SHA256:
        raise ValueError("unverified pilot scope set")
    return tuple(windows)


def prepare(openings, pin, out):
    registry, selected = candidate(read_file(openings, maximum=receipts.MAX_BYTES), pin)
    encoded = (json.dumps(registry, indent=1, sort_keys=True) + "\n").encode()
    digest = sha256(encoded).hexdigest()
    rosters = _rosters(digest, selected)
    out.mkdir(mode=0o700)
    receipts._publish(out / "p_panel_cases_clear.json", encoded)
    paths, planned = [], []
    for stage, roster, scope, name in _windows(rosters):
        path = out / name
        _, summary = panel._preview(roster, CARD, stage, 2, scope, path)
        paths.append(path)
        planned.append(summary["scope_sha256"])
    checked = receipts.review(paths)
    if ([s["scope_sha256"] for s in checked["scopes"]] != planned
            or checked["slot_count"] != 80 or checked["max_spend_microusd"] != 19_000_000):
        raise ValueError("pilot receipt reconciliation failed")
    # Bind the registry and ordered canary/remainder byte hashes together for Poet intake.
    review_pin = _receipt_pin(digest, planned)
    return dict(cases_sha256=digest, pilot_receipts_sha256=review_pin, openings=len(registry["cases"]),
                pilot=len(selected), slots=checked["slot_count"], max_spend_microusd=checked["max_spend_microusd"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--openings", type=Path, required=True)
    parser.add_argument("--openings-sha256", required=True)
    parser.add_argument("--out", type=Path, required=True, help="new private directory")
    args = parser.parse_args()
    try:
        result = prepare(args.openings, args.openings_sha256, args.out)
    except (OSError, ValueError, TypeError, KeyError, RecursionError, bank.PPanelError, campaign.PPanelCampaignError):
        parser.exit(1, "refused: check the private opening record, scope and new directory\n")
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
