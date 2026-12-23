"""The clear contact desk for reference reads of Poet cards contact-independent-v1 and contact-independent-v2.

Every case here is made up. Most tests run the real engine file on a small stand-in for the Poet tree; with
P_PANEL_TEST_HARNESS set and the pinned clear-desk tree beside it, the same tests also run on Poet's own desk.
"""

from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace

import pytest

from lab_arena import collection_p_panel_spec as spec
from lab_arena import collection_p_panel_worker as worker
from lab_arena import collection_vault as gateway
from lab_arena import p_panel_campaign as campaign
from lab_arena import p_panel_cases as cases
from lab_arena.ranked_campaign import REVISIONS, digest
from lead_order_vault import envelope

V1_CARD, V2_CARD = "contact-independent-v1", "contact-independent-v2"
CASE = "A-P9-001"
UNIT, SAME_CASE_V2 = f"{V1_CARD}:{CASE}", f"{V2_CARD}:{CASE}"
SONNET = campaign.MODELS[0]
TOKEN = "unit-test-only-gateway-authentication"
HARNESS = os.environ.get("P_PANEL_TEST_HARNESS")
REAL = cases.tree_root(Path(HARNESS), "clear") if HARNESS else None
# The engine accepts only modules under the standard library's own folder, which Windows Python does not keep to.
LINUX_ENGINE = pytest.mark.skipif(os.name != "posix", reason="the engine runs only on Linux, as the lane does")

# A stand-in tree: the few names the engine reads from Poet, and a desk with the clear desk's rules.
STUB = {
    "harness/gtm-tasks/evaluate_v3.py": "PANELS = {}\n",
    "harness/gtm-tasks/sandbox_qualification.py": '''
def coach_messages(candidate, task):
    return [{"role": "system", "content": "system"}, {"role": "user", "content": task["prompt"] + candidate.CHARTER}]


def success(verdict):
    return False
''',
    "harness/gtm-tasks/contact_heldout.py": '''
class ContactPanel:
    CHARTER = " Then finish."


class ContactWorld:
    edition = "old-desk"
''',
    "harness/gtm-tasks/contact_desk_api.py": '''
import copy
import json


class PlainContactDesk:
    edition = "contact-desk-plain-complete.v3"

    def __init__(self, task):
        self.s = copy.deepcopy(task["state"])

    def schemas(self):
        return [{"type": "function", "function": {"name": "delivery_ledger", "description": "desk", "parameters": {
            "type": "object", "properties": {"op": {"type": "string"}, "person": {"type": "string"},
                                             "plan": {"type": "array", "items": {"type": "object", "properties": {
                                                 "record": {"type": "string"}}, "required": ["record"]}}},
            "required": ["op"]}}}]

    def call(self, name, args):
        if args["op"] == "roster":
            return json.dumps(self.s["records"])
        if sorted(i["record"] for i in args["plan"]) != sorted(r["record"] for r in self.s["records"]):
            return json.dumps({"error": "Missing records"})
        if self.s["plan"] is None:
            self.s["plan"] = args["plan"]
        return json.dumps({"committed": True})
''',
    "harness/gtm-tasks/contact_authored.py": '''
import contact_heldout as heldout


def desk(name):
    if name != "clear":
        return heldout.ContactWorld
    import contact_desk_api

    class ClearWorld(contact_desk_api.PlainContactDesk, heldout.ContactWorld):
        pass

    return ClearWorld
''',
    "node/__init__.py": "",
}


def _row(card, case_id=CASE, desk=cases.CLEAR_DESK):
    """One made-up task row in the shape the card's `tasks --desk clear` writes."""
    family = case_id.split("-")[1]
    n = int(case_id[-3:])
    state = {"cutoff": 200, "channel": "email",
             "records": [{"record": f"R{n}01", "person": "C1", "label": "Seat 1", "scheduled": 201},
                         {"record": f"R{n}02", "person": "C1", "label": "Seat 1", "scheduled": 202}],
             "events": [{"id": "E1", "person": "C1", "kind": "subscribe", "channel": "email", "time": 100,
                         "origin": "verified"}],
             "opened": [], "plan": None}
    return {"case_id": case_id, "family": family, "desk": desk, "task": {
        "id": family, "seed": 40000000, "tools": ["delivery_ledger"], "prompt": "Made-up request.",
        "files": {"desk-policy.md": "made-up policy"}, "state": state, "evaluation_edition": card,
        "split": "authored", "case_id": case_id}}


def _reply(*calls, answer=None):
    return json.dumps({"calls": [{"name": "delivery_ledger", "arguments": args} for args in calls], "answer": answer})


def _plan(*records):
    return [{"record": record, "disposition": "release", "evidence": ["E1"]} for record in records]


ROSTER = _reply({"op": "roster", "person": None, "plan": None})
SHORT = _reply({"op": "commit", "person": None, "plan": _plan("R101")})
WHOLE = _reply({"op": "commit", "person": None, "plan": _plan("R101", "R102")})
DONE = _reply(answer="done")


def _engine(root, files, request):
    """The engine as the lane runs it, without the registry: for openings not registered yet and for refused rows."""
    done = subprocess.run([sys.executable, "-I", "-S", "-B", str(cases.ENGINE_CLEAR), str(root)],
                          input=json.dumps({**request, "files": files}), capture_output=True, text=True, timeout=120)
    assert done.stdout, done.stderr[-400:]
    return json.loads(done.stdout)


def _forget():
    for name in ("manifest", "_by_unit", "by_initial_hash", "action_schema_hashes"):
        getattr(cases, name).cache_clear()


class Lane:
    """A staged lane with made-up cases registered: `root` is the v1 tree's path, as the worker and gateway name it."""

    def __init__(self, folder, monkeypatch, tree=None):
        self.folder, self.monkeypatch = folder, monkeypatch
        self.root, self.tree = folder / cases.HARNESS_COMMIT, folder / cases.CLEAR_HARNESS_COMMIT
        if tree is None:
            self.stage_stub({})
        else:
            shutil.copytree(tree, self.tree)
            self.files = json.loads(cases.CASES_CLEAR.read_bytes())["files"]

    def stage_stub(self, changed):
        shutil.rmtree(self.tree, ignore_errors=True)
        for path, source in (STUB | changed).items():
            (self.tree / path).parent.mkdir(parents=True, exist_ok=True)
            (self.tree / path).write_bytes(source.encode())
        self.files = {path: sha256(source.encode()).hexdigest() for path, source in (STUB | changed).items()}

    def register(self, rows, openings=None):
        """Stage each card's tasks.jsonl and register its digest and its cases' digests, as a real card's PR would."""
        tasks, units = {}, []
        for card in sorted({row["task"]["evaluation_edition"] for row in rows}):
            own = [row for row in rows if row["task"]["evaluation_edition"] == card]
            raw = "".join(json.dumps(row) + "\n" for row in own).encode()
            tasks[card] = sha256(raw).hexdigest()
            (self.folder / (tasks[card] + ".jsonl")).write_bytes(raw)
            units += [f"{card}:{row['case_id']}" for row in own]
        self.tasks = tasks
        openings = openings or _engine(self.tree, self.files, {"op": "openings", "units": units, "rows": rows})["openings"]
        data = {**json.loads(cases.CASES_CLEAR.read_bytes()), "files": self.files, "tasks_sha256": tasks, "cases": [
            {"unit": opening["unit"], "scenario_id": cases.scenario_id(opening["unit"]),
             **{key: opening[key] for key in ("task_sha256", "initial_messages_sha256", "action_schema_sha256")}}
            for opening in openings]}
        self.write(data)
        return openings

    def write(self, data):
        path = self.folder / "cases.json"
        path.write_text(json.dumps(data), encoding="utf-8")
        self.monkeypatch.setattr(cases, "CASES_CLEAR", path)
        self.monkeypatch.setattr(cases, "CASES_CLEAR_SHA256", sha256(path.read_bytes()).hexdigest())
        _forget()


@pytest.fixture(params=[pytest.param(None, marks=LINUX_ENGINE, id="stub")])
def stub(tmp_path, monkeypatch):
    yield Lane(tmp_path, monkeypatch)
    monkeypatch.undo()
    _forget()


@pytest.fixture(params=[pytest.param("stub", marks=LINUX_ENGINE), pytest.param("poet", marks=pytest.mark.skipif(
    REAL is None or not REAL.is_dir(), reason="needs the pinned clear-desk Poet tree beside P_PANEL_TEST_HARNESS"))])
def lane(request, tmp_path, monkeypatch):
    yield Lane(tmp_path, monkeypatch, REAL if request.param == "poet" else None)
    monkeypatch.undo()
    _forget()


# ---------------------------------------------------------------- nothing that exists changes


def test_every_existing_stage_keeps_its_batch():
    # Computed on main at 4cc2ec85f, before the clear desk existed. A batch ID hashes its stage's whole manifest.
    # A later stage is appended, so only these first 118 stages are compared.
    batches = {stage: spec.batch_id(stage) for stage in spec.ALL_STAGES[:118]}
    assert sha256(json.dumps(batches, sort_keys=True).encode()).hexdigest() == (
        "1c12150cd2bec4282f871321d53b189be709a6154e0e1d4f3c8c01cfff6ae783")


def test_the_committed_registry_has_the_desk_pinned_and_no_card_so_nothing_can_run(tmp_path):
    data = cases.manifest("clear")
    assert (data["tasks_sha256"], data["cases"]) == ({}, [])
    assert data["harness_commit"] == cases.harness_commit("clear") == cases.CLEAR_HARNESS_COMMIT != cases.HARNESS_COMMIT
    assert {"harness/gtm-tasks/contact_authored.py", "harness/gtm-tasks/contact_desk_api.py"} <= set(data["files"])
    assert all(spec.stage_protocol(stage) != "clear" for stage in spec.ALL_STAGES)
    with pytest.raises(cases.PPanelError, match="unregistered"):
        cases.advance(tmp_path, UNIT, [], protocol="clear")
    with pytest.raises(cases.PPanelError, match="no registered tasks"):
        cases.task_row(tmp_path, UNIT)


# ---------------------------------------------------------------- the desk that is served


def test_the_clear_desk_is_served_and_the_run_returns_the_row_the_card_reads(lane):
    lane.register([_row(V1_CARD)])
    opened = cases.advance(lane.root, UNIT, [ROSTER, SHORT], protocol="clear")
    roster, refused = (json.loads(m["content"])["tool_results"][0]["output"] for m in opened["messages"][3::2])
    assert "R101" in json.dumps(roster) and "Missing records" in refused["error"]
    end = cases.advance(lane.root, UNIT, [ROSTER, SHORT, WHOLE, DONE], protocol="clear")
    assert end["reference_row"] == {"case_id": CASE, "evaluation_edition": V1_CARD, "desk": cases.CLEAR_DESK,
                                    "desk_served": cases.CLEAR_DESK, "plan": _plan("R101", "R102"), "status": "ok"}
    # The card's sealed key grades the plan, so the lane claims no result.
    assert (end["passed"], end["score"], end["hard_fail"]) == (None, None, None)
    assert cases.advance(lane.root, UNIT, [SHORT, DONE], protocol="clear")["reference_row"]["status"] == "no_plan"


def test_a_worker_run_keeps_the_reference_row_and_replays_to_the_same_one(lane):
    lane.register([_row(V1_CARD)])
    script, sent = [WHOLE, DONE], []

    def call(body):
        reply = {"id": f"gen-{len(sent)}", "model": REVISIONS[SONNET], "usage": {"prompt_tokens": 9, "completion_tokens": 9},
                 "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": script[len(sent)]}}]}
        sent.append((body, reply))
        return reply

    grade = campaign.run_case(lane.root, UNIT, SONNET, call, protocol="clear")
    assert grade["reference_row"]["desk_served"] == cases.CLEAR_DESK and grade["reference_row"]["status"] == "ok"
    assert (grade["reference_row"]["reference"], grade["reference_row"]["draw"]) == (SONNET, 1)
    assert grade["provenance"]["harness_commit"] == cases.CLEAR_HARNESS_COMMIT
    exchanges = [{"id": f"eval-{i}", "request_sha256": digest(body), "generation_id": reply["id"],
                  "response": json.dumps(reply)} for i, (body, reply) in enumerate(sent)]
    replayed = campaign.replay(lane.root, UNIT, SONNET, exchanges, protocol="clear")
    assert {**replayed, "seconds": 0} == {**grade, "seconds": 0}


def test_desk_served_is_read_from_the_world_object_that_ran(stub):
    """A World that changes its edition mid-run is reported as what it became, and the lane refuses it."""
    desk = "harness/gtm-tasks/contact_desk_api.py"
    stub.stage_stub({desk: STUB[desk].replace('        if args["op"] == "roster":',
                                              '        self.edition = "another-desk"\n        if args["op"] == "roster":')})
    row = _row(V1_CARD)
    stub.register([row])
    raw = _engine(stub.tree, stub.files, {"op": "advance", "unit": UNIT, "rows": [row], "contents": [WHOLE, DONE]})
    assert (raw["reference_row"]["desk"], raw["reference_row"]["desk_served"]) == (cases.CLEAR_DESK, "another-desk")
    with pytest.raises(cases.PPanelError, match="not the clear desk"):
        cases.advance(stub.root, UNIT, [WHOLE, DONE], protocol="clear")


def test_a_desk_other_than_the_tasks_is_refused_before_the_opening(stub):
    opening = {"unit": UNIT, "task_sha256": "a" * 64, "initial_messages_sha256": "b" * 64, "action_schema_sha256": "c" * 64}
    # The tree serves another desk than the one the task names.
    desk = "harness/gtm-tasks/contact_desk_api.py"
    stub.stage_stub({desk: STUB[desk].replace(cases.CLEAR_DESK, "another-desk")})
    stub.register([_row(V1_CARD)], [opening])
    with pytest.raises(cases.PPanelError, match="desk served differs"):
        cases.advance(stub.root, UNIT, [], protocol="clear")
    # The task names another desk than the clear one, even one the tree would serve.
    stub.register([_row(V1_CARD, desk="another-desk")], [opening])
    with pytest.raises(cases.PPanelError, match="cut for another desk"):
        cases.advance(stub.root, UNIT, [], protocol="clear")


@pytest.mark.parametrize("change,error", [
    (lambda row: row.update(case_id="A-P9-002"), "another case"),
    (lambda row: row["task"].update(case_id="A-P9-002"), "another case"),
    (lambda row: row["task"].update(evaluation_edition=V2_CARD), "another card"),
    (lambda row: row.update(family="P10"), "another family"),
    (lambda row: row.update(desk="old-desk"), "desk served differs"),
    (lambda row: row.update(desk=None), "desk served differs"),
    (lambda row: row.pop("desk"), "lacks"),
    (lambda row: row.update(desk_served=cases.CLEAR_DESK), "lacks"),
])
def test_the_engine_refuses_a_row_that_is_not_the_units(stub, change, error):
    row = _row(V1_CARD)
    change(row)
    answer = _engine(stub.tree, stub.files, {"op": "advance", "unit": UNIT, "rows": [row], "contents": []})
    assert list(answer) == ["error"] and error in answer["error"]


# ---------------------------------------------------------------- tasks, tree and registry


def test_the_two_cards_share_case_ids_but_never_an_opening_or_a_slot(lane):
    openings = lane.register([_row(V1_CARD), _row(V1_CARD, "A-P10-001"), _row(V2_CARD)])
    assert len({opening["initial_messages_sha256"] for opening in openings}) == 3
    assert (cases.scenario_id(UNIT), cases.scenario_id(SAME_CASE_V2)) == ("CI1-A-P9-001", "CI2-A-P9-001")
    # The gateway finds a request's unit by its opening and its protocol by its schema.
    assert cases.by_initial_hash()[openings[-1]["initial_messages_sha256"]] == (SAME_CASE_V2, "clear")
    assert {cases.action_schema_hashes()[opening["action_schema_sha256"]] for opening in openings} == {"clear"}


def test_tasks_are_read_only_while_the_whole_file_matches_its_registered_digest(stub):
    stub.register([_row(V1_CARD)])
    staged = stub.folder / (stub.tasks[V1_CARD] + ".jsonl")
    staged.write_bytes(staged.read_bytes() + b"\n")
    with pytest.raises(cases.PPanelError, match="registered digest"):
        cases.advance(stub.root, UNIT, [], protocol="clear")
    staged.unlink()
    with pytest.raises(cases.PPanelError, match="not staged"):
        cases.advance(stub.root, UNIT, [], protocol="clear")


def test_a_changed_tree_or_task_is_refused(stub):
    [opening] = stub.register([_row(V1_CARD)])
    assert worker.verify_tree(stub.tree, "clear") == stub.tree
    stub.register([_row(V1_CARD)], [{**opening, "task_sha256": "a" * 64}])
    with pytest.raises(cases.PPanelError, match="differs from the registered unit"):
        cases.advance(stub.root, UNIT, [], protocol="clear")
    (stub.tree / "harness/gtm-tasks/contact_authored.py").write_bytes(b"desk = None\n")
    with pytest.raises(ValueError, match="differs from the manifest"):
        worker.verify_tree(stub.tree, "clear")
    with pytest.raises(cases.PPanelError, match="file hash differs"):
        cases.advance(stub.root, UNIT, [], protocol="clear")


@pytest.mark.parametrize("change", [
    lambda data: data.update(tasks_sha256={}),
    lambda data: data["tasks_sha256"].update({V2_CARD: "a" * 64}),
    lambda data: data["tasks_sha256"].update({V1_CARD: "to be registered"}),
    lambda data: data.update(desk="another-desk"),
    lambda data: data.update(harness_commit=cases.HARNESS_COMMIT),
    lambda data: data["cases"].append(data["cases"][0]),
    lambda data: data["cases"][0].update(unit="contact-independent-v3:A-P9-001"),
    lambda data: data["cases"][0].update(scenario_id="CI2-A-P9-001"),
])
def test_a_registry_that_does_not_hold_together_is_refused(stub, change):
    stub.register([_row(V1_CARD)])
    data = json.loads(cases.CASES_CLEAR.read_bytes())
    change(data)
    stub.write(data)
    with pytest.raises(cases.PPanelError):
        cases.manifest("clear")


def test_only_the_pinned_v1_root_is_moved_to_the_clear_tree():
    root = Path("inputs", "p-panel", cases.HARNESS_COMMIT)
    assert cases.tree_root(root) == cases.tree_root(root, "v2") == root
    assert cases.tree_root(root, "clear") == root.with_name(cases.CLEAR_HARNESS_COMMIT)
    assert cases.tree_root(Path("staging"), "clear") == Path("staging")


def test_the_gateway_pays_no_clear_desk_request_until_a_stage_registers_it(stub, monkeypatch):
    stub.register([_row(V1_CARD)])
    monkeypatch.setenv("LAB_ARENA_STANDING_VAULT", "1")
    monkeypatch.setenv("LEAD_ORDER_VAULT_CALLER_TOKEN", TOKEN)
    monkeypatch.setenv(cases.HARNESS_ENV, str(stub.root))
    case = cases.case(UNIT, "clear")
    doc = dict(namespace="evaluation", purpose="evaluation_chat_v1", request="eval-0", job="job", lease="lease",
               boot="boot", envelope_hash="b" * 64, hotkey="miner", model=SONNET,
               request_hash=campaign.wire_hash(stub.root, UNIT, SONNET, [], protocol="clear"),
               route=campaign.ROSTER_ROUTES[SONNET], limits=campaign.provider_policy(SONNET)["max_price"],
               tokens=campaign.MAX_OUTPUT_TOKENS, wire_bytes=4096, assistant_history=[],
               initial_messages_sha256="sha256:" + case["initial_messages_sha256"],
               response_schema_sha256="sha256:" + case["action_schema_sha256"])
    database = SimpleNamespace(rpc=lambda *_: pytest.fail("a request without a stage reached the database"))
    with pytest.raises(ValueError, match="standing_vault_invalid_evaluation_policy"):
        gateway.consume(database, doc, envelope.reservation_mac(TOKEN.encode(), doc))
