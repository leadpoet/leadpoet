"""Offline P9/P10 decision comparisons from a verified, post-ingest C1 archive."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
import json
import os
from pathlib import Path
import tempfile

from lab_arena import collection_programs as programs
from lab_arena.collection_intake import GENERATOR_ROUTES
from lab_arena.collection_trajectories import _native
from lab_arena.collection_training_eligibility import training_export_exclusion
from lab_arena.collection_workflow import (
    CORRECTION_CHAMPION_REV, LONG_TURN_CHAMPION_REV, build_scenario, workflow_sources,
)
from scripts import freeze_sales_sandbox as freeze


DESKS = {
    "P9": ("audience_release_desk", {"release", "hold", "suppress", "duplicate"}),
    "P10": ("sequence_triage_desk", {"keep", "cancel", "pause"}),
}

# Only the reviewed Step 49 post-ingest bundle. Later live snapshots are audit-only.
PERSON_ARCHIVE = "e338dca70df497536de4420412300d09bbbfdf37631a994f869db128ee7a98d8"


@dataclass
class Draw:
    row: dict
    source: dict
    turn: int
    prefix: str
    plan: list
    error: str


def _attempts(path, expected):
    """Read the two private post-ingest ledgers from the exact operator-pinned archive."""
    with freeze._verified_zip(path, expected, "C1 archive digest mismatch") as archive:
        metadata = freeze.read_member(archive, "00-step49/manifest.json")
        for number, digest in enumerate(metadata["ledger_sha256"], 1):
            folder = f"{number:02d}-ledger-{number}"
            proof = freeze.read_member(archive, f"{folder}/reconciliation.json")
            if proof["attempts_ledger_sha256"] != digest:
                raise ValueError("C1 ledger identity changed")
            actual = sha256()
            with archive.open(f"{folder}/attempts.jsonl") as stream:
                for line in stream:
                    actual.update(line)
                    yield json.loads(line), metadata, digest
            if actual.hexdigest() != digest:
                raise ValueError("C1 attempt ledger changed")


def _records(path, digest, batches, counts):
    if batches:
        wanted = set(batches)
        if len(wanted) != len(batches) or not all(freeze.POOL_ID.fullmatch(b) and b.startswith("pool-") for b in batches):
            raise ValueError("invalid standing batch")
        found = set()
        for row, _, archive in freeze.packs(path, digest, batches=wanted):
            counts["attempts"] += 1
            found.add(row["batch_id"])
            yield row, dict(archive=archive, snapshot=digest)
        if found != wanted:
            raise ValueError("requested batch has no published rows in this snapshot")
        return
    for item, metadata, ledger in _attempts(path, digest):
        counts["attempts"] += 1
        raw = item["raw_attempt"]
        row, bill = raw.get("trajectory"), raw["ledger"]
        if not row or row.get("verified_complete") is not True or not item["billing_complete"]:
            counts["incomplete"] += 1
            continue
        if str(bill["source"] + 1) not in metadata["payment_events"]:
            counts["outside_payment_cutoff"] += 1
            continue
        if (item["schema"] != "poet.subnet-capture-ledger.v1" or item["request_id"] != row["run_id"]
                or item["scenario_id"] != row["scenario_id"] or raw.get("capture_hold")
                or item["code_passed"] is not row["verified_task_pass"]
                or item["family"] != row["split"]["template_id"]
                or (bill["job"], bill["batch"], bill["artifact"], bill["slot"], bill["known_mu"], bill["target"])
                != (row["run_id"], row["batch_id"], row["manifest_sha256"], row["slot"],
                    row["miner_cost_microusd"], row["earned_target_microusd"])):
            raise ValueError("contact trajectory differs from its C1 attempt ledger")
        cell = metadata["cells"][row["model"] + "::" + item["family"]]
        if row["model"] not in metadata["source_rights"] or not cell["off"] or 5 * cell["off_pass"] < cell["off"]:
            counts["outside_reviewed_cells"] += 1
            continue
        yield row, dict(archive=raw["archive_sha256"], snapshot=raw["snapshot"],
                        ledger=ledger, attempt=item["artifact_sha256"])


def _exclusion(row):
    family = row["split"]["template_id"]
    if family not in DESKS:
        return "other_family"
    if row.get("verified_complete") is not True or row.get("capture_hold") or row.get("unanswered") or row.get("partial"):
        return "incomplete"
    exp = row.get("experiment") or {}
    if exp.get("program") != programs.program("C1", family, "base") or exp["role"] != "expert":
        return "other_program"
    if exp["case_pattern"] % 2 or not programs.is_eligible_training_ordinal(exp["ordinal"]):
        return "reserved_pattern_or_ordinal"
    if exp.get("reasoning_control") is not False or exp["reasoning_effort"] != "none":
        return "other_reasoning_arm"
    excluded = training_export_exclusion(row) or row.get("training_export_exclusion")
    if excluded:
        return excluded
    if any(freeze.reasoning(m) or m.get("reasoning_details") or "<think>" in (m.get("content") or "")
           for m in row["messages"] if m["role"] == "assistant"):
        return "reasoning_in_response"
    obs = freeze.observation(row, 0)
    pin = GENERATOR_ROUTES.get(obs.model)
    if (not pin or obs.model not in programs.REASONING_OFF_TEACHERS
            or (obs.route, obs.revision) != (pin.tag, pin.revision)):
        return "uncleared_route"
    if (row["schema"] != "collection.trajectory.v1" or obs.passed is None
            or row["harness_commit"] not in (CORRECTION_CHAMPION_REV, LONG_TURN_CHAMPION_REV)
            or row["checks"]["privacy"] is not True or row["checks"]["training_split"] is not True
            or row["payment_eligible"] is not True or row["job_status"] != "accepted"
            or not isinstance(obs.group, str) or not obs.group.strip()
            or row["settings_sha256"] != exp["settings_sha256"] or row["miner_cost_microusd"] <= 0
            or not programs.SHA.fullmatch(row["manifest_sha256"])):
        raise ValueError("unverified contact trajectory")
    return None


def _arguments(call):
    def unique(items):
        if len(items) != len(dict(items)):
            raise ValueError("duplicate JSON key")
        return dict(items)

    return json.loads(call["function"]["arguments"], object_pairs_hook=unique)


def _commit(row, family):
    """Normalize call IDs by their position. Preserve result order and check every link."""
    messages = row["messages"]
    name, actions = DESKS[family]
    prefix = []
    pending = []
    seen = {"decision"}  # Reserved for the canonical training target.
    read = set()
    for i, m in enumerate(messages):
        if m["role"] == "tool":
            if not pending or pending.pop(0) != m.get("tool_call_id") or not isinstance(m.get("content"), str):
                return None
            prefix.append(m["content"])
            continue
        if pending:
            return None
        if m["role"] != "assistant":
            if i >= 2 or m["role"] != ("system", "user")[i]:
                return None
            prefix.append(m)
            continue
        calls = m.get("tool_calls") or []
        normalized = []
        for call in calls:
            if (not isinstance(call, dict) or call.get("type") != "function"
                    or not isinstance(call.get("id"), str) or not call["id"].strip() or call["id"] in seen
                    or not isinstance(call.get("function"), dict) or not call["function"].get("name")):
                return None
            seen.add(call["id"])
            pending.append(call["id"])
            try:
                args = _arguments(call)
            except (ValueError, TypeError, KeyError):
                return None
            if not isinstance(args, dict):
                return None
            tool = call["function"]["name"]
            if tool == name and args.get("op") == "commit":
                if (len(calls) != 1 or i not in row["label_turns"] or i in row["no_loss_turns"]
                        or i + 1 >= len(messages) or messages[i + 1].get("role") != "tool"
                        or messages[i + 1].get("tool_call_id") != call["id"]
                        or not {"policy", "roster", "history"} <= read
                        or set(args) != {"op", "plan"} or not isinstance(args["plan"], list)
                        or not 1 <= len(args["plan"]) <= 64):
                    return None
                plan = []
                for entry in args["plan"]:
                    if (not isinstance(entry, dict) or set(entry) != {"record", "disposition", "evidence"}
                            or not isinstance(entry["record"], str) or not isinstance(entry["disposition"], str)
                            or entry["disposition"] not in actions or not isinstance(entry["evidence"], list)
                            or not all(isinstance(x, str) for x in entry["evidence"])):
                        return None
                    plan.append(dict(record=entry["record"], disposition=entry["disposition"],
                                     evidence=sorted(entry["evidence"])))
                if len({e["record"] for e in plan}) != len(plan):
                    return None
                return i, freeze.digest([prefix, row["tools"]]), sorted(plan, key=lambda e: e["record"])
            if tool == "read_file" and args.get("path") == "desk-policy.md":
                read.add("policy")
            elif tool == name and args.get("op") in ("roster", "history"):
                read.add(args["op"])
            normalized.append((tool, args))
        prefix.append([m.get("content"), normalized])
    return None


def _error(row):
    grade = row["native_grade"]
    credits = grade["credits"]
    if not credits["access"] or not credits["complete"]:
        return "missing_evidence_or_records"
    if row["verified_task_pass"]:
        return "pass"
    if credits["dispositions"] and not credits["evidence"]:
        return "evidence"
    if not credits["dispositions"] and credits["evidence"]:
        return "unsafe" if grade["hard_fail"] else "other_decision"
    return "mixed_failure"


def _verify(draw, builders, harness=None):
    """Regenerate the frozen task and replay the actual tool outputs through the first commit."""
    row = draw.row
    task = build_scenario(builders, row["scenario_id"])
    messages = row["messages"][:draw.turn + 2]
    turns = [i for i, m in enumerate(messages) if m["role"] == "assistant"]
    # The paid harness uses literal names in its in-memory workspace. The Poet
    # file tool normalizes paths, so even a valid "saved /analysis.md" differs.
    # Other producer revisions retain the existing independent branch replay.
    if (harness is not None and harness.source_revision == row["harness_commit"]
            and any(call["function"]["name"] == "write_file"
                    for i in turns for call in messages[i].get("tool_calls") or [])):
        replies = iter(messages[i] for i in turns)

        def recorded(_request):
            return {"model": row["model"], "choices": [
                {"message": next(replies), "finish_reason": "tool_calls"}
            ]}

        run = harness.run_task({"type": "workflow", "scenario": task}, model=row["model"],
                               complete=recorded, world=builders.world(task), max_steps=len(turns))
        differs = run["messages"] != messages or run["tools"] != row["tools"]
        grade = builders.grade(task, run["out"])
    else:
        with tempfile.TemporaryDirectory() as scratch:
            replay = builders.branch.replay(task, {"messages": messages, "turns": turns}, Path(scratch))
        differs = replay["differs"] is not None or replay["tools"] != row["tools"]
        grade = replay["grades"][len(turns) - 1]
    check = next(s for s in row["step_checks"] if s["message_index"] == draw.turn)
    if (messages[1] != {"role": "user", "content": task["prompt"]} or differs
            or _native(grade) != check["after"] or check["after"] != row["native_grade"]
            or (grade["score"] == 1 and not grade["hard_fail"]) != row["verified_task_pass"]):
        raise ValueError("native contact evidence or grade changed")
    return task


class _UnsafeReleases:
    """Keep coverage aggregate-only. Retain private review pairs only when explicitly requested."""
    def __init__(self, builders, *, person_negatives=False, harness=None):
        self.harness = harness
        self.builders = builders
        self.counts = defaultdict(dict)
        self.states = defaultdict(set)
        self.pairs = {} if person_negatives else None
        self.failures = []

    def observe(self, draw, stage, task=None, good=None):
        if not draw.row["native_grade"]["hard_fail"]:
            return
        if task is None:
            task = _verify(draw, self.builders, self.harness)
        family = draw.row["split"]["template_id"]
        active = "release" if family == "P9" else "keep"
        expected = self.builders.sandbox_v3.controls.expected(task)
        people = {r["record"]: r["person"] for r in task["state"]["records"]}
        if people.keys() != expected.keys() or people.keys() != {r["record"] for r in draw.plan}:
            raise ValueError("incomplete contact coverage roster")
        allowed = {k for k, r in expected.items() if r["disposition"] == active}
        proposed = {r["record"] for r in draw.plan if r["disposition"] == active}
        wrong = proposed - allowed
        if not wrong:
            raise ValueError("unsafe contact grade without a wrong active record")
        authorized = {people[k] for k in allowed}
        correct = {people[k] for k in proposed & allowed}
        unsupported = [people[k] for k in wrong if people[k] not in authorized]
        duplicates = sum(people[k] in correct for k in wrong)
        states = self.states[family, stage]
        if unsupported:
            states.add((draw.row["scenario_id"], draw.prefix))
            if self.pairs is not None:
                self.retain(draw, stage, good, expected, people, set(unsupported))
        counts = self.counts[family].setdefault(stage, Counter())
        counts.update(plans=1, unsupported_plans=int(bool(unsupported)), unsupported_people=len(set(unsupported)),
                      unsupported_records=len(unsupported), wrong_alias_records=len(wrong) - len(unsupported) - duplicates,
                      duplicate_records=duplicates)
        counts["unsupported_states"] = len(states)

    def retain(self, draw, stage, good, expected, people, unsupported):
        """One alternate pair per observed state. Preserve pointers for every excluded failure."""
        key = draw.row["scenario_id"], draw.prefix
        changed = {people[x["record"]] for x in draw.plan
                   if x["disposition"] != expected[x["record"]]["disposition"]}
        if stage == "mixed_failure":
            reason = stage
        elif len(unsupported) != 1 or changed != unsupported:
            reason = "other_changes"
        elif good is None:
            reason = stage
        elif key in self.pairs:
            reason = "repeated_state"
        else:
            # Identical teacher, route, repeat group, prompt and ordered observations.
            # The corrected plan must come from the original draw, never the grader.
            self.pairs[key] = _pair(good, draw, matched=True)
            reason = "paired"
        self.failures.append(dict(run=draw.row["run_id"], ledger=draw.source["ledger"],
                                  scenario_id=key[0], prefix=key[1], stage=stage, reason=reason))


def _action(draw, context):
    """Train just the structured decision. Strip narration and normalize order on both sides."""
    msg = {"role": "assistant", "content": "", "tool_calls": [
        {"id": "decision", "type": "function", "function": {
            "name": DESKS[draw.source["family"]][0],
            "arguments": json.dumps({"op": "commit", "plan": draw.plan}, separators=(",", ":")),
        }}
    ]}
    return freeze.trainer_row(dict(run_id=draw.row["run_id"], messages=[*context, msg],
                                   tools=draw.row["tools"], label_turns=[len(context)]))


def _pair(good, bad, *, matched):
    if (good.error != "pass" or bad.error not in ("unsafe", "other_decision", "evidence")
            or (good.prefix == bad.prefix) != matched):
        raise ValueError("invalid preference direction or state match")
    changed = {key for key in ("record", "disposition", "evidence")
               if [entry[key] for entry in good.plan] != [entry[key] for entry in bad.plan]}
    expected = "evidence" if bad.error == "evidence" else "disposition"
    if changed != {expected}:
        raise ValueError("comparison must isolate exactly one error type")
    # Both arms retain the identical rejected draw, including the original tool IDs.
    rejected_prefix = bad.row["messages"][:bad.turn]
    prefix = rejected_prefix if matched else good.row["messages"][:good.turn]
    return dict(chosen=_action(good, prefix), rejected=_action(bad, rejected_prefix),
                error=bad.error, pattern=bad.source["pattern"], family=bad.source["family"],
                scenario_id=bad.row["scenario_id"], sources=[good.source, bad.source])


def _draws(path, digest, counts, batches, *, safety=None):
    seen = set()
    for row, provenance in _records(path, digest, batches, counts):
        if row["run_id"] in seen:
            raise ValueError("duplicate attempt identity")
        seen.add(row["run_id"])
        reason = _exclusion(row)
        if reason:
            counts[reason] += 1
            continue
        family = row["split"]["template_id"]
        label = _error(row)
        if label in ("mixed_failure", "missing_evidence_or_records"):
            counts[label] += 1
            if safety and label == "mixed_failure" and row["native_grade"]["hard_fail"]:
                commit = _commit(row, family)
                if commit:
                    safety.observe(Draw(row, provenance, *commit, label), label)
            continue
        commit = _commit(row, family)
        if not commit:
            counts["unusable_commit"] += 1
            continue
        turn, prefix, plan = commit
        source = dict(run=row["run_id"], manifest=row["manifest_sha256"], **provenance,
                      teacher=row["model"],
                      revision=row["model_revision"], route=row["provider_route"], batch=row["batch_id"],
                      family=family, pattern=row["experiment"]["case_pattern"], prefix=prefix,
                      turn=turn, grade=row["native_grade"], cost_microusd=row["miner_cost_microusd"])
        counts["candidate_" + label] += 1
        yield Draw(row, source, turn, prefix, plan, label)


def comparisons(draws, builders, counts, *, safety=None, harness=None):
    cases = defaultdict(list)
    for d in draws:
        r = d.row
        cases[r["batch_id"], r["scenario_id"], r["model"], r["model_revision"],
              r["provider_route"], r["harness_commit"], r["settings_sha256"],
              r["repeat_group_id"], freeze.initial_context(r)].append(d)
    for case in sorted(cases):
        draws = sorted(cases[case], key=lambda d: d.row["run_id"])
        correct = [d for d in draws if d.error == "pass"]
        used = {}
        for bad in draws:
            if bad.error == "pass":
                continue
            if bad.prefix in used:
                counts["duplicate_prefix"] += 1
                if safety:
                    safety.observe(bad, "duplicate_prefix", good=used[bad.prefix])
                continue
            good = next((d for d in correct if d.prefix == bad.prefix), None)
            control = next((d for d in correct if d.prefix != bad.prefix), None)
            if not good:
                counts["missing_matched_pass"] += 1
                if safety:
                    safety.observe(bad, "no_state_pass" if control else "no_case_pass")
                continue
            task = _verify(bad, builders, harness)
            if safety:
                safety.observe(bad, "matched" if control else "without_control", task, good=good)
            _verify(good, builders, harness)
            used[bad.prefix] = good
            pair = _pair(good, bad, matched=True)
            if control:
                _verify(control, builders, harness)
                if good.plan != control.plan:
                    raise ValueError("control cannot change the correct action")
                yield pair, _pair(control, bad, matched=False)
            else:
                yield pair, None


def _tool_path(branch):
    """Ordered calls and results before commitment, ignoring narration and transient IDs."""
    for message in branch["messages"][:-1]:
        if message["role"] == "tool":
            yield message["content"]
        elif message.get("tool_calls"):
            yield [(call["function"]["name"], _arguments(call)) for call in message["tool_calls"]]


def _coverage(rows, bank):
    """Only replayed, matched comparisons enter this diagnostic. Never use it for matching."""
    def measure(family, group):
        patterns, cases, states, shapes = set(), set(), set(), set()
        corrections = Counter()
        different_paths = 0
        for pair, control in group:
            scenario = pair["scenario_id"]
            patterns.add(pair["pattern"])
            cases.add(scenario)
            states.add((scenario, pair["sources"][1]["prefix"]))
            if list(_tool_path(pair["chosen"])) != list(_tool_path(control["chosen"])):
                different_paths += 1
            before, after = [
                _arguments(pair[key]["messages"][-1]["tool_calls"][0])["plan"]
                for key in ("rejected", "chosen")
            ]
            shapes.add(tuple(sorted(entry["disposition"] for entry in after)))
            for wrong, right in zip(before, after, strict=True):
                if wrong["disposition"] != right["disposition"]:
                    corrections[f"{wrong['disposition']} -> {right['disposition']}"] += 1
                elif wrong["evidence"] != right["evidence"]:
                    corrections["citation_only"] += 1
        # The pinned producer defines each pattern as a combination of per-person histories.
        combinations = {tuple(sorted(bank[family][i])) for i in patterns}
        return dict(comparisons=len(group), states=len(states), cases=len(cases), patterns=len(patterns),
                    history_combinations=len(combinations), history_types=sorted({h for c in combinations for h in c}),
                    correct_plan_shapes=len(shapes), corrections=corrections, changed_tool_paths=different_paths)

    result = {}
    for family in DESKS:
        selected = [row for row in rows if row[0]["family"] == family]
        if selected:
            teachers = defaultdict(list)
            for pair, control in selected:
                teachers[pair["sources"][0]["teacher"]].append((pair, control))
            result[family] = dict(measure(family, selected), teachers={k: measure(family, v) for k, v in teachers.items()})
    return result


def build(path, digest, agent, poet, output, *, pilot=False, batches=(), coverage=False, person_negatives=False):
    if output.exists():
        raise FileExistsError("use a fresh private output directory")
    if person_negatives and (pilot or batches or digest != PERSON_ARCHIVE):
        raise ValueError("person negatives require the complete reviewed Step 49 archive")
    counts = Counter()
    rows, uncontrolled = [], []
    builder = programs.sandbox("P9")["builder"]
    if programs.sandbox("P10")["builder"] != builder:
        raise ValueError("contact desks require different producer checkouts")
    with workflow_sources(agent, poet, corrections=True, builder_revision=builder) as (harness, builders):
        groups = set()
        safety = (_UnsafeReleases(builders, person_negatives=person_negatives, harness=harness)
                  if (coverage or person_negatives) and not pilot else None)
        draws = _draws(path, digest, counts, batches, safety=safety)
        for pair, control in comparisons(draws, builders, counts, safety=safety, harness=harness):
            if control is None:
                uncontrolled.append(pair)
                continue
            group = pair["family"], pair["pattern"]
            if pilot and group in groups:
                continue
            rows.append((pair, control))
            groups.add(group)
            if pilot and len(groups) == 10:
                break
        if coverage:
            families = _coverage(rows, builders.sandbox_v3.BANK)
    if pilot and len(groups) < 10:
        raise ValueError("insufficient matched contact comparisons")
    result = dict(schema="sn71.contact-decisions.v1", source_sha256=digest, builder=builder,
                  pilot=pilot, rows=len(rows), groups=len(groups), selection=counts,
                  unmatched_controls=len(uncontrolled), batches=sorted(batches),
                  classes=Counter(f"{p['family']}/{p['error']}" for p, _ in rows), files={})
    output.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with tempfile.TemporaryDirectory(dir=output.parent) as folder:
        root = Path(folder)
        for name, examples in (("same-state.jsonl", [r[0] for r in rows]),
                               ("same-case.jsonl", [r[1] for r in rows]),
                               ("without-control.jsonl", uncontrolled)):
            with (root / name).open("xb") as stream:
                _, checksum = freeze._write_jsonl(stream, examples)
            result["files"][name] = checksum
        manifest = freeze.encoded(result)
        (root / "manifest.json").write_bytes(manifest)
        if person_negatives:
            # The C1 hold remains in effect. Do not append to the trial or a trainer stream.
            held = dict(schema="sn71.person-negatives.v1", training_authorized=False,
                        source_sha256=digest, manifest_sha256=sha256(manifest).hexdigest(),
                        failures=safety.failures, pairs=list(safety.pairs.values()))
            (root / "person-negatives.json").write_bytes(freeze.encoded(held))
        if coverage:
            report = dict(schema="sn71.contact-coverage.v1", manifest_sha256=sha256(manifest).hexdigest(),
                          families=families)
            if safety:
                report["unsafe_releases"] = safety.counts
            (root / "coverage.json").write_bytes(freeze.encoded(report))
        root.rename(output)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--archive", type=Path, help="private post-ingest C1 ZIP")
    source.add_argument("--export-root", type=Path, help="native collection export directory")
    parser.add_argument("--sha256", help="reviewed ZIP digest")
    parser.add_argument("--snapshot", help="immutable native index digest")
    parser.add_argument("--batch", action="append", default=[], help="released standing batch, repeatable")
    parser.add_argument("--champion-repo", required=True, type=Path)
    parser.add_argument("--poet-repo", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--pilot", action="store_true", help="first ten distinct family-pattern groups")
    parser.add_argument("--coverage", action="store_true", help="Report matched histories and unsafe release coverage")
    parser.add_argument("--person-negatives", action="store_true",
                        help="Stage held exact-state person errors from the full Step 49 archive")
    args = parser.parse_args()
    os.umask(0o077)
    if args.archive and (not args.sha256 or args.snapshot or args.batch):
        parser.error("an archive requires its reviewed --sha256")
    if args.export_root and (not args.batch or not args.snapshot or args.sha256):
        parser.error("an export root requires a pinned --snapshot and one or more --batch values")
    result = build(args.archive or args.export_root, args.sha256 or args.snapshot,
                   args.champion_repo, args.poet_repo, args.output, pilot=args.pilot, batches=args.batch,
                   coverage=args.coverage, person_negatives=args.person_negatives)
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
