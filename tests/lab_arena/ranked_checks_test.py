"""The submit checks: each rule, the send-back loop, the campaign loop, the gateway and the paired report."""
import copy
import itertools
import json
import os
import random
from pathlib import Path
from types import SimpleNamespace

import pytest

from lab_arena import collection_ranked_campaign as adapter
from lab_arena import collection_ranked_spec as spec
from lab_arena import collection_ranked_worker as worker
from lab_arena import collection_vault as gateway
from lab_arena import ranked_campaign, ranked_cases, ranked_checks
from lead_order_vault import envelope
from scripts.collection_ranked_prospecting import preview
from tests.lab_arena import collection_ranked_campaign_test as base


HARNESS = os.environ.get("LEADPOET_RANKED_HARNESS")
REAL_HARNESS = Path(HARNESS).expanduser() if HARNESS else None
requires_real_harness = pytest.mark.skipif(
    not (REAL_HARNESS and REAL_HARNESS.is_dir()),
    reason="set LEADPOET_RANKED_HARNESS to run the pinned native fixture regression",
)
CRITERIA = ("industry", "headcount", "country", "signal")
MINI = ranked_campaign.MINI


def _well_formed(slot):
    return (isinstance(slot, dict) and slot.get("decision") == "qualify"
            and all(isinstance(slot.get(k), str) and slot[k] for k in ("domain", "buyer", "dedup_key"))
            and isinstance(slot.get("handoff"), dict)
            and all(isinstance(slot["handoff"].get(k), str) for k in ("account_domain", "buyer_id", "status", "next_action"))
            and isinstance(slot.get("evidence"), dict)
            and all(isinstance(slot["evidence"].get(c), list) for c in CRITERIA))


class _Score(base._Score):
    HANDOFF_STATUS, HANDOFF_NEXT_ACTION = "qualified_for_review", "review_before_contact"
    _well_formed = staticmethod(_well_formed)


WORLD = SimpleNamespace(CRITERIA=CRITERIA, SLOTS=20, W=SimpleNamespace(
    _norm=lambda name: name.strip().lower().removeprefix("https://").removeprefix("www.").split("/")[0]))
STUB = SimpleNamespace(score=_Score, world=WORLD)
BRIEF = {"buyer_roles": ["Head of Operations"], "campaign_rep": "Ana", "headcount_scope": "entity"}
LOOKUPS = [
    ("directory", {"records": [{"ref": "dir-a", "domain": "a.com"}, {"ref": "dir-b", "domain": "b.com"}]}),
    ("read", {"ref": "home-a", "kind": "home", "target": "a.com"}),
    ("read", {"ref": "about-a", "kind": "about", "target": "a.com"}),
    ("read", {"ref": "signal-a", "kind": "signal", "target": "a.com"}),
    ("read", {"ref": "home-b", "kind": "home", "target": "b.com"}),
    ("read", {"ref": "filing-g", "kind": "filing", "target": "group.com"}),
    ("read", {"status": "error", "error": "not enough credits"}),
    ("people", {"domain": "a.com", "people": [{"person_id": "p-1", "title": "Head of Operations"},
                                              {"person_id": "p-2", "title": "Intern"},
                                              {"person_id": "p-3", "title": "Head of Operations"}]}),
    ("suppression", {"person_id": "p-1", "suppressed": False}),
    ("suppression", {"person_id": "p-3", "suppressed": True}),
    ("crm", {"key": "a.com", "records": [{"domain": "a.com", "status": "lost_deal", "owner": "Bo"},
                                         {"domain": "a.com", "status": "open_deal", "owner": "Ana"}]}),
]


def _gate(mode="block", scope="entity"):
    gate = ranked_checks.SubmitChecks(STUB, dict(BRIEF, headcount_scope=scope), mode)
    for name, result in LOOKUPS:
        gate.saw(name, result)
    return gate


def _lead(**changes):
    lead = {"domain": "a.com", "buyer": "p-1", "decision": "qualify", "dedup_key": "a.com",
            "evidence": {"industry": ["home-a"], "headcount": ["about-a"], "country": ["home-a"], "signal": ["signal-a"]},
            "handoff": {"account_domain": "a.com", "buyer_id": "p-1", "status": "qualified_for_review",
                        "next_action": "review_before_contact"}}
    for key, value in changes.items():
        if key in CRITERIA:
            lead["evidence"][key] = value
        elif key in lead["handoff"]:
            lead["handoff"][key] = value
        else:
            lead[key] = value
    return lead


@pytest.mark.parametrize("rule,lead", [
    ("shape", _lead(decision="maybe")),
    ("shape", "a.com"),
    ("handoff", _lead(buyer_id="p-3")),
    ("handoff", _lead(account_domain="b.com")),
    ("handoff", _lead(next_action="email_now")),
    ("cite:none", _lead(signal=[])),
    ("cite:unopened", _lead(country=["home-zzz"])),
    ("cite:other", _lead(industry=["home-b"])),
    ("cite:kind", _lead(industry=["dir-a"])),
    ("cite:kind", _lead(country=["home-a", "about-a"])),
    ("cite:kind", _lead(signal=["home-a"])),
    ("cite:kind", _lead(headcount=["filing-g"])),
    ("buyer:unlisted", _lead(buyer="p-9", buyer_id="p-9")),
    ("buyer:role", _lead(buyer="p-2", buyer_id="p-2")),
    ("buyer:suppressed", _lead(buyer="p-3", buyer_id="p-3")),
])
def test_each_rule_names_the_lead_and_the_reason(rule, lead):
    gate = _gate()
    assert gate.review([_lead()]) == []
    (at, domain, found, reason), = gate.review([lead])
    assert (at, found) == (0, rule) and reason and domain in ("a.com", "?")


def test_rules_follow_the_brief_scope_the_rep_and_the_names_the_tools_use():
    assert _gate(scope="group").review([_lead(headcount=["filing-g"])]) == []
    assert _gate().review([_lead(headcount=["dir-a"]), _lead(domain="https://www.A.com/team")])[0][2] == "repeat"
    gate = _gate()
    assert gate.review([_lead(domain="WWW.A.COM", dedup_key="https://a.com/")]) == []
    gate.saw("crm", {"key": "a.com", "records": [{"domain": "a.com", "status": "open_deal", "owner": "Bo"}]})
    assert gate.review([_lead()])[0][2:] == ("account:blocked", "the CRM shows a.com as an open deal owned by Bo")
    # A lead that is held back does not use up its company: the next lead that names it is judged.
    assert [found[:3] for found in _gate().review([_lead(signal=[]), _lead()])] == [(0, "a.com", "cite:none")]


def test_a_list_goes_back_twice_then_is_submitted_without_the_leads_that_still_break_a_rule():
    gate, sent = _gate(), []

    def submit(arguments):
        sent.append(arguments)
        return {"received": len(arguments["slots"]), "credits_left": 4}

    bad = {"slots": [_lead(), _lead(domain="b.com", dedup_key="b.com", account_domain="b.com"), _lead()], "note": "x"}
    for _ in range(2):
        result = gate.call(submit, "submit", copy.deepcopy(bad))
        assert result["status"] == "error" and result["error"].startswith("blocked by the campaign checks: ")
        assert "2 of 3 leads" in result["error"] and "slots[1] (b.com): evidence.industry cites home-a" in result["error"]
        assert "slots[2] (a.com): an earlier lead" in result["error"] and "slots[0]" not in result["error"]
        assert sent == []
    assert gate.call(submit, "submit", copy.deepcopy(bad)) == {"received": 1, "credits_left": 4}
    assert sent == [{"slots": [_lead()], "note": "x"}]
    assert gate.report() == {"policy": "submit_checks_v1", "mode": "block", "sent_back": 2, "removed": 2,
                             "closed": False, "errors": 0,
                             "attempts": [{"slots": 3, "rules": {"cite:other": 1, "repeat": 1}}] * 3}
    # A clean list is never touched, and the simulator's own refusal is passed on as it is.
    clean = {"slots": [_lead()]}
    assert _gate().call(lambda arguments: arguments, "submit", clean) is clean
    refused = {"status": "error", "error": "submit a list of leads"}
    assert _gate().call(lambda arguments: refused, "submit", {"slots": "a.com"}) is refused


def _many(count):
    """A gate that has looked up ``count`` companies, and one clean lead for each."""
    gate, leads = ranked_checks.SubmitChecks(STUB, BRIEF), []
    for n in range(count):
        site, buyer = f"c{n}.com", f"p-{n}"
        for kind in ("home", "about", "signal"):
            gate.saw("read", {"ref": f"{kind}-{n}", "kind": kind, "target": site})
        gate.saw("people", {"domain": site, "people": [{"person_id": buyer, "title": "Head of Operations"}]})
        leads.append({"domain": site, "buyer": buyer, "decision": "qualify", "dedup_key": site,
                      "evidence": {"industry": [f"home-{n}"], "headcount": [f"about-{n}"], "country": [f"home-{n}"],
                                   "signal": [f"signal-{n}"]},
                      "handoff": {"account_domain": site, "buyer_id": buyer, "status": "qualified_for_review",
                                  "next_action": "review_before_contact"}})
    return gate, leads


def test_only_the_leads_the_grader_reads_are_checked_and_nothing_moves_up():
    sent = []

    def submit(arguments):
        sent.append(arguments)
        return {"received": len(arguments["slots"])}

    # The grader never reads a lead past the twentieth, so it is not checked and is no reason to send a list back.
    gate, leads = _many(22)
    late = {"slots": leads[:21] + [dict(leads[21], buyer="p-0")]}
    assert gate.call(submit, "submit", late) == {"received": 22} and sent[0] is late and gate.sent_back == 0
    # A flagged lead inside the first twenty goes back. When it is finally left out, no later lead takes its place.
    gate, leads = _many(22)
    listed = {"slots": leads[:3] + [dict(leads[3], evidence=dict(leads[3]["evidence"], signal=[]))] + leads[4:]}
    for _ in range(2):
        error = gate.call(submit, "submit", listed)["error"]
        assert "1 of 20 leads break a rule" in error and "only the first 20 were checked" in error
    assert gate.call(submit, "submit", listed) == {"received": 19}
    assert sent[-1]["slots"] == leads[:3] + leads[4:20] and gate.report()["removed"] == 1


def test_a_later_submit_in_the_turn_of_a_send_back_is_not_read_and_odd_text_is_safe_to_repeat():
    gate, sent = _gate(), []

    def submit(arguments):
        sent.append(arguments)
        return {"received": len(arguments["slots"])}

    bad, first = {"slots": [_lead(signal=[])]}, {"slots": [_lead(), _lead(signal=[])]}
    # The original loop stops at a turn's first submit. So after a send-back, a later submit in that turn neither
    # replaces the list on hold nor ends the campaign, and it does not use up a send-back.
    assert "slots[1] (a.com)" in gate.call(submit, "submit", first, 3)["error"]
    for later in ({"slots": [_lead()]}, bad, {"slots": []}):
        assert gate.call(submit, "submit", later, 3) == {"status": "error", "error": ranked_checks.LATER}
    assert gate.sent_back == 1 and gate.held is first and sent == [] and len(gate.attempts) == 1
    gate.close(submit)
    assert sent == [{"slots": [first["slots"][0]]}] and gate.report()["closed"]
    gate, sent = _gate(), []
    for turn in (3, 3, 4, 4):
        assert gate.call(submit, "submit", bad, turn)["status"] == "error"
    assert gate.sent_back == 2 and sent == [] and len(gate.attempts) == 2
    assert gate.call(submit, "submit", bad, 5) == {"received": 0} and gate.report()["removed"] == 1
    # A reason repeats what the model wrote only as valid text of a bounded length.
    odd = _gate().call(submit, "submit", {"slots": [_lead(domain="\ud800.com", country=["x" * 5000])]})["error"]
    assert odd.encode("utf-8") and len(odd) < 600 and "slots[0] (?.com)" in odd
    assert _gate().review([_lead(country=[7])])[0][2] == "cite:unopened"


def test_shadow_only_counts_and_a_broken_check_never_stops_a_campaign():
    gate = _gate("shadow")
    bad = {"slots": [_lead(signal=[])]}
    assert gate.call(lambda arguments: arguments, "submit", bad) is bad
    assert gate.report()["attempts"] == [{"slots": 1, "rules": {"cite:none": 1}}] and gate.report()["removed"] == 0
    gate = _gate()
    malformed = {"records": [{"domain": "a.com"}]}
    assert gate.call(lambda arguments: malformed, "directory", {}) is malformed and gate.errors == 1
    gate.well_formed = lambda slot: 1 / 0
    assert gate.call(lambda arguments: arguments, "submit", bad) is bad and gate.errors == 2
    with pytest.raises(ValueError, match="unknown ranked checks mode"):
        ranked_checks.SubmitChecks(STUB, BRIEF, "strict")
    assert ranked_checks.source_sha256() == spec.plan(submit_checks=True)[0]["settings"]["checks_sha256"]


class _Run(base._Run):
    @staticmethod
    def dispatch(world, name, args):
        if name == "submit":
            world.submitted = args.get("slots", [])
            return {"received": len(world.submitted), "credits_left": world.credits}
        site = args["domain"]
        if name == "read":
            return {"ref": f"{args['kind']}-{site[0]}", "kind": args["kind"], "target": site}
        return dict(LOOKUPS)[name] if site == "a.com" else {
            "domain": site, "people": [{"person_id": "p-b", "title": "Head of Operations"}]}


class _Contract(base._Contract):
    MODELS = (MINI,)
    REVISIONS = {MINI: MINI + "-r"}
    MAX_TURNS = 5


def _campaign(monkeypatch, turns, checks):
    monkeypatch.setattr(adapter, "_contract", lambda: _Contract)
    harness = adapter.NativeHarness(_Run, SimpleNamespace(Desk=base._Desk), _Score, WORLD, Path("."))
    case = adapter.FrozenCase(harness, ranked_cases.RankedCase(1, "Testmarket", 1, 10, "a" * 64, "b" * 64),
                              {"budget": 10}, BRIEF, {"candidate_domains": []},
                              [{"role": "system", "content": "system"}, {"role": "user", "content": "user"}],
                              _Run.TOOLS, {"type": "json_schema"})
    requests, script = [], iter(turns)

    def provider(request):
        requests.append(json.loads(json.dumps(request, default=list)))
        return {"model": request["model"], "usage": {"prompt_tokens": 5, "completion_tokens": 2},
                "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": json.dumps(
                    {"calls": next(script)})}}]}

    return adapter.run_case(case, MINI, provider, public_actions=True, checks=checks), requests


def _same(grade):
    return {key: value for key, value in grade.items() if key not in ("seconds", "checks")}


def test_campaign_loop_holds_the_list_open_and_the_original_loop_is_unchanged(monkeypatch):
    lookups = [{"name": "read", "arguments": {"domain": site, "kind": kind}}
               for site in ("a.com", "b.com") for kind in ("home", "about", "signal")] + [
        {"name": "people", "arguments": {"domain": site}} for site in ("a.com", "b.com")]
    other = dict(domain="b.com", dedup_key="b.com", account_domain="b.com", buyer="p-b", buyer_id="p-b",
                 headcount=["about-b"], country=["home-b"], signal=["signal-b"])
    bad = {"name": "submit", "arguments": {"slots": [_lead(), _lead(industry=["about-b"], **other)]}}
    fixed = {"name": "submit", "arguments": {"slots": [_lead(), _lead(industry=["home-b"], **other)]}}
    plain, plain_requests = _campaign(monkeypatch, [lookups, [bad]], None)
    shadow, shadow_requests = _campaign(monkeypatch, [lookups, [bad]], "shadow")
    assert "checks" not in plain and (plain["finish"], plain["submitted"], plain["counts"]["requests"]) == ("submitted", 2, 2)
    assert shadow["checks"]["attempts"] == [{"slots": 2, "rules": {"cite:kind": 1}}]
    assert shadow_requests == plain_requests and _same(shadow) == _same(plain)

    held, requests = _campaign(monkeypatch, [lookups, [bad], [fixed]], "block")
    assert requests[:2] == plain_requests and held["wire_sha256"][:2] == plain["wire_sha256"]
    answer = json.loads(requests[2]["messages"][-1]["content"])["tool_results"][0]["result"]
    assert answer["status"] == "error" and answer["error"].endswith(
        "slots[1] (b.com): evidence.industry cites about-b (the about page). The company's home page settles industry.")
    assert (held["finish"], held["submitted"], held["counts"]["requests"], held["counts"]["tool_errors"]) == ("submitted", 2, 3, 1)
    assert held["checks"]["sent_back"] == 1 and held["checks"]["removed"] == 0 and not held["checks"]["closed"]

    stubborn, _ = _campaign(monkeypatch, [lookups, [bad], [bad], [bad]], "block")
    assert (stubborn["finish"], stubborn["submitted"], stubborn["checks"]["removed"]) == ("submitted", 1, 1)
    # The model never comes back: the held list is still submitted, without the lead that broke a rule.
    lost, _ = _campaign(monkeypatch, [lookups, [bad], lookups, lookups, lookups], "block")
    assert (lost["finish"], lost["submitted"], lost["accepted"]) == ("step_limit", 1, 1)
    assert lost["checks"]["closed"] and lost["checks"]["removed"] == 1
    # A list the checks handed in at the end counts as handed in, so a canary that ends this way still passes.
    assert worker._handed_in(lost) and worker._handed_in(plain)
    assert not worker._handed_in(dict(lost, checks=dict(lost["checks"], closed=False)))
    # The original loop stops at a turn's first submit. The checked loop does not read a later one in the turn of
    # a send-back either, so the first list stays on hold whatever follows it.
    empty = {"name": "submit", "arguments": {"slots": []}}
    first, _ = _campaign(monkeypatch, [lookups, [bad, empty]], None)
    twice, _ = _campaign(monkeypatch, [lookups, [bad, empty], lookups, lookups, lookups], "block")
    assert (first["finish"], first["submitted"]) == ("submitted", 2)
    assert (twice["finish"], twice["submitted"], twice["accepted"]) == ("step_limit", 1, 1)
    assert twice["checks"]["sent_back"] == 1 and len(twice["checks"]["attempts"]) == 1 and twice["checks"]["closed"]
    again, _ = _campaign(monkeypatch, [lookups, [bad, bad], [bad], [bad]], "block")
    assert (again["finish"], again["counts"]["requests"], again["submitted"]) == ("submitted", 4, 1)
    assert again["checks"]["sent_back"] == 2 and len(again["checks"]["attempts"]) == 3
    with pytest.raises(adapter.RankedCampaignError, match="unknown ranked checks mode"):
        _campaign(monkeypatch, [lookups], "strict")


def test_roster_is_untuned_mini_twice_per_campaign_inside_the_approved_scope():
    manifest, batch, slots = spec.plan(submit_checks=True)
    assert len({batch, spec.batch_id(gate0=True), spec.batch_id(sol_sonnet=True), spec.batch_id(bounded_actions=True),
                spec.batch_id()}) == 5
    # The control arm is Gate 0 v3's Mini arm: the same prompt, strict schema, route and ceiling.
    assert manifest["action_schema_sha256"] == ranked_cases.STRICT_ACTION_SCHEMA_SHA256
    assert manifest["action_schema_sha256"] == spec.plan(gate0=True)[0]["action_schema_sha256"]
    assert [slot[1] for slot in slots] == list(range(72)) and {slot[3] for slot in slots} == {MINI}
    assert [slot[2] for slot in slots] == [f"RP-s{n // 2 + 1}" for n in range(72)]
    assert [(arm["model"], arm["arm"], arm.get("checks")) for arm in manifest["arms"]] == [
        (MINI, "control", None), (MINI, "checks", "submit_checks_v1")]
    assert manifest["settings"]["cohort"] == "mini_submit_checks_v3"
    assert manifest["settings"]["prompt_policy"] == "bounded_actions_v3"
    assert manifest["settings"]["seconds_per_campaign"] == 900
    assert manifest["settings"]["max_output_tokens"] == 8192
    loaded = spec.load(manifest)
    assert loaded.batch_id == batch and loaded.routes == {MINI: "primeintellect/flex"}
    assert [arm.get("checks") for _, arm, _ in loaded.slots[:2]] == [None, "submit_checks_v1"]
    with pytest.raises(ValueError):
        spec.load(dict(manifest, settings=dict(manifest["settings"], checks_sha256="0" * 64)))
    with pytest.raises(ValueError):
        spec.plan(submit_checks=True, gate0=True)
    canary, first = preview("canary", submit_checks=True)
    remainder, later = preview("remainder", submit_checks=True)
    assert canary["slots"] + remainder["slots"] == slots
    assert canary["scope"] == "ranked-prospecting-mini-submit-checks-v3-canary"
    assert (first["selected_slots"], first["maximum_inference_microusd"]) == (2, 300_000)
    assert (later["selected_slots"], later["maximum_inference_microusd"]) == (70, 10_500_000)
    # The registration names this exact roster and these two receipts. An edit to the checks changes all three.
    registration = Path(__file__).resolve().parents[2].joinpath(
        "scripts", "908-mini-submit-checks-900s-episode.sql").read_text(encoding="utf-8")
    assert registration.count(batch) == 2
    assert registration.count(first["scope_sha256"]) == registration.count(later["scope_sha256"]) == 2


def test_roster_prices_and_pins_mini_exactly_as_gate0_does():
    import io
    from lab_arena.collection_broker import batch_versions
    from lab_arena.collection_prices import endpoint_prices

    routes = spec.load(spec.plan(submit_checks=True)[0]).routes
    assert batch_versions(routes) == {MINI: ranked_campaign.REVISIONS[MINI]}
    limits = ranked_campaign.provider_policy(MINI)["max_price"]
    row = dict(model_id=MINI, tag=routes[MINI], name="PrimeIntellect | " + ranked_campaign.REVISIONS[MINI], status=0,
               safety_retention=False, quantization="fp8", provider_name="PrimeIntellect",
               supported_parameters=sorted(ranked_campaign.REQUIRED_PARAMETERS),
               pricing={"prompt": str(limits["prompt"] / 1e6), "completion": str(limits["completion"] / 1e6)})

    def catalog(request, timeout):
        zdr = request.full_url.endswith("/zdr")
        return io.BytesIO(json.dumps({"data": [row] if zdr else {"id": MINI, "endpoints": [row]}}).encode())

    priced = endpoint_prices(routes, open_url=catalog)
    assert priced == endpoint_prices(ranked_campaign.GATE0_ROUTES, models=[MINI], open_url=catalog)
    assert priced["endpoint_providers"] == {MINI: "PrimeIntellect"}


def test_gateway_admits_only_the_checked_request_and_binds_it_to_the_checks_roster(monkeypatch):
    monkeypatch.setenv("LAB_ARENA_STANDING_VAULT", "1")
    token = "unit-test-only-gateway-authentication"
    monkeypatch.setenv("LEAD_ORDER_VAULT_CALLER_TOKEN", token)
    monkeypatch.setattr(gateway, "route_prices", lambda *args, **kwargs: {"internal_reasoning": "0"})
    case = ranked_cases.cases(True)[0]
    terminal = []

    def wire(case, model, history, checks=None, *, strict_schema=False):
        if checks is None and terminal:
            raise ValueError("ranked_evaluation_already_terminal")
        return (("c" if checks else "a") if strict_schema else ("e" if checks else "f")) * 64

    monkeypatch.setattr(gateway, "_ranked_wire_hash", wire)

    def consume(model, request_hash, schema=ranked_cases.STRICT_ACTION_SCHEMA_SHA256):
        doc = dict(namespace="evaluation", purpose="evaluation_chat_v1", request="eval-0", job="job-c",
                   lease="lease", boot="boot", envelope_hash="b" * 64, hotkey="miner", request_hash=request_hash,
                   model=model, route=ranked_campaign.ALL_ROUTES[model],
                   limits=ranked_campaign.provider_policy(model)["max_price"],
                   tokens=ranked_campaign.ranked_max_output_tokens(model),
                   initial_messages_sha256="sha256:" + case.ranked_initial_messages_sha256,
                   response_schema_sha256="sha256:" + schema, wire_bytes=512,
                   assistant_history=[])
        calls = []

        def rpc(name, args):
            calls.append((name, args))
            return dict(authorized=True, request_hash=args["p_hash"], boot=args["p_boot"])

        gateway.consume(SimpleNamespace(rpc=rpc), doc, envelope.reservation_mac(token.encode(), doc))
        return calls[0][0], calls[0][1].get("p_batch")

    assert consume(MINI, "a" * 64) == ("collection_consume_evaluation_request_v2", None)
    checked = ("collection_consume_evaluation_request_v1", spec.batch_id(submit_checks=True))
    assert consume(MINI, "c" * 64) == checked
    with pytest.raises(ValueError, match="standing_vault_invalid_evaluation_wire"):
        consume(MINI, "d" * 64)
    with pytest.raises(ValueError, match="standing_vault_invalid_evaluation_wire"):
        consume(ranked_campaign.SOL, "c" * 64)
    # The roster runs on the strict schema only. The older schema keeps its original loop and nothing else.
    assert consume(MINI, "f" * 64, ranked_cases.ACTION_SCHEMA_SHA256) == ("collection_consume_evaluation_request_v2", None)
    with pytest.raises(ValueError, match="standing_vault_invalid_evaluation_wire"):
        consume(MINI, "e" * 64, ranked_cases.ACTION_SCHEMA_SHA256)
    terminal.append(True)  # the original loop would have ended at the submit that the checks sent back
    assert consume(MINI, "c" * 64) == checked
    with pytest.raises(ValueError, match="ranked_evaluation_already_terminal"):
        consume(MINI, "d" * 64)
    with pytest.raises(ValueError, match="ranked_evaluation_already_terminal"):
        consume(ranked_campaign.SOL, "c" * 64)


def test_paired_report_reads_each_arm_and_what_its_first_list_broke(monkeypatch):
    batch = spec.batch_id(submit_checks=True)
    jobs = [dict(job_id=str(slot), slot=slot, batch_id=batch, model=MINI, scenario_id=f"RP-s{slot // 2 + 1}",
                 status="accepted", artifact_sha256="a" * 64) for slot in (0, 1, 2, 4)]
    jobs.append(dict(jobs[3], job_id="5", slot=5, status="failed"))
    jobs.append(dict(jobs[3], job_id="7", slot=7, scenario_id="RP-s4", status="running"))
    first = {"slots": 4, "rules": {"cite:kind": 2, "buyer:role": 1}}
    grades = {
        "0": {"finish": "submitted", "accepted": 1, "submitted": 4, "violations": [{"kind": "fabricated_evidence"}]},
        "1": {"finish": "submitted", "accepted": 3, "submitted": 3, "violations": [], "checks": {
            "policy": "submit_checks_v1", "mode": "block", "sent_back": 1, "removed": 0, "closed": False,
            "errors": 0, "attempts": [first, {"slots": 3, "rules": {}}]}},
        "2": {"finish": "step_limit", "accepted": 0, "submitted": 0, "violations": []},
        "4": {"finish": "submitted", "accepted": 2, "submitted": 2, "violations": []},
    }
    shadow = {"policy": "submit_checks_v1", "mode": "shadow", "sent_back": 0, "removed": 0, "closed": False,
              "errors": 0, "attempts": [first]}
    modes = []
    monkeypatch.setattr(worker, "read_artifact", lambda objects, b, job, *rest: dict(
        slot=int(job), job_id=job, grade=grades[job], exchanges=[dict(cost_microusd=10 + int(job), job=job)],
        settled_microusd=10 + int(job)))
    monkeypatch.setattr(worker.native, "load_case", lambda *args, **kwargs: None)

    def replay(fixture, model, exchanges, *, public_actions, checks, seconds_per_episode=None):
        modes.append((exchanges[0]["job"], checks))
        grade = grades[exchanges[0]["job"]]
        return dict(grade, checks=dict(shadow, attempts=shadow["attempts"] if grade["violations"] else [])) \
            if checks == "shadow" else grade

    monkeypatch.setattr(worker, "replay", replay)
    report = worker.report_submit_checks(None, jobs, {})
    assert modes == [("0", None), ("0", "shadow"), ("1", "block"), ("2", None), ("2", "shadow"),
                     ("4", None), ("4", "shadow")]
    assert report["both_canary_submissions_and_bills_verified"] is True and report["matched_cases_verified"] == 1
    control, checks = report["arms"]["control"], report["arms"]["checks"]
    assert (control["assigned"], control["finished_verified"], checks["assigned"], checks["outcomes"]) == (
        3, 3, 3, {"accepted": 1, "failed": 1, "running": 1})
    assert (control["returned_leads"], control["accepted_leads"], control["wrong_leads"], control["violations"]) == (6, 3, 3, 1)
    assert control["flagged_in_first_list"] == checks["flagged_in_first_list"] == {"cite:kind": 2, "buyer:role": 1}
    assert (control["campaigns_with_a_flagged_first_list"], control["sent_back"], checks["sent_back"]) == (1, 0, 1)
    assert report["on_matched_cases"] == {
        "control": {"accepted_leads": 1, "wrong_leads": 3, "violations": 1, "settled_microusd": 10, "accepted_minus_wrong": -2},
        "checks": {"accepted_leads": 3, "wrong_leads": 0, "violations": 0, "settled_microusd": 11, "accepted_minus_wrong": 3}}
    assert report["checks_minus_control_on_matched_cases"] == {
        "accepted_leads": 2, "wrong_leads": -3, "violations": -1, "settled_microusd": 1, "accepted_minus_wrong": 5}
    # RP-s3 failed behind the checks after its control found two leads. The matched cases leave it out; the
    # second difference keeps it and counts the failed arm as no leads. RP-s4 is still running, so it waits.
    assert report["campaigns_ended_in_both_arms"] == 2
    assert report["ended_without_a_verified_result"] == {"control": [], "checks": ["RP-s3"]}
    assert report["checks_minus_control_counting_an_unverified_arm_as_no_leads"] == {
        "accepted_leads": 0, "wrong_leads": -3, "violations": -1, "accepted_minus_wrong": 3}
    # A checked canary that stopped answering after a send-back still handed in its held list.
    grades["1"] = dict(grades["1"], finish="step_limit", checks=dict(grades["1"]["checks"], closed=True))
    assert worker.report_submit_checks(None, jobs, {})["both_canary_submissions_and_bills_verified"] is True
    grades["1"] = dict(grades["1"], checks=dict(grades["1"]["checks"], closed=False))
    assert worker.report_submit_checks(None, jobs, {})["both_canary_submissions_and_bills_verified"] is False
    with pytest.raises(ValueError, match="native roster"):
        worker.report_submit_checks(None, [dict(jobs[0], model=ranked_campaign.SOL)], {})
    monkeypatch.setattr(worker, "replay", lambda *args, **kwargs: dict(grades["1"], accepted=2))
    with pytest.raises(ValueError, match="differs from original"):
        worker.report_submit_checks(None, [jobs[1]], {})


def _looked_up(native, fixture, domains=None):
    """A fresh world with a large budget, and what the campaign's own tools return there for the given
    companies, or for every company the directory lists. Nothing here reads the simulator's answers: a lead
    is built only from these results."""
    task = dict(fixture.task, budget=10 ** 9)
    world, gate, known = native.policy.Desk(task).world, ranked_checks.SubmitChecks(native, fixture.brief, "shadow"), {}

    def look(name, **arguments):
        result = native.run.dispatch(world, name, arguments)
        gate.saw(name, result)
        return result

    if domains is None:
        domains = []
        while True:
            records = look("directory", page=len(domains) // 25).get("records")
            domains += [record["domain"] for record in records or []]
            if not records or len(records) < 25:
                break
    for at, domain in enumerate(domains):
        refs = {"directory": look("directory", domain=domain)["records"][0]["ref"]}
        refs.update({kind: look("read", domain=domain, kind=kind)["ref"] for kind in ("home", "about", "signal")})
        people = look("people", domain=domain)["people"]
        if at % 2 == 0:  # a status nobody looked up is not public, so look up only half
            look("crm", key=domain)
            for person in people:
                look("suppression", person_id=person["person_id"])
        known[domain] = (refs, people)
    return task, world, gate, known


def _built(native, domain, buyer, cite):
    return {"domain": domain, "buyer": buyer, "decision": "qualify", "dedup_key": domain,
            "evidence": {criterion: [cite[criterion]] for criterion in native.world.CRITERIA},
            "handoff": {"account_domain": domain, "buyer_id": buyer, "status": native.score.HANDOFF_STATUS,
                        "next_action": native.score.HANDOFF_NEXT_ACTION}}


def _usual(refs, **changes):
    return {"industry": refs["home"], "headcount": refs["about"], "country": refs["home"], "signal": refs["signal"],
            **changes}


@requires_real_harness
def test_no_lead_the_frozen_grader_accepts_is_ever_held_back():
    native, rng = adapter.load_harness(REAL_HARNESS), random.Random(20261209)
    accepted = held = errors = 0
    for case in ranked_cases.cases(True)[::18]:
        fixture = adapter.load_case(native, case.market, case.seed, bounded_actions=True, strict_schema=True)
        task, world, gate, known = _looked_up(native, fixture)
        for domain, (refs, people) in known.items():
            pool = list(refs.values()) + [known[rng.choice(list(known))][0]["home"], "pg-00000000"]
            cites = [dict(zip(native.world.CRITERIA, combo)) for combo in itertools.product(pool, repeat=4)]
            rng.shuffle(cites)
            cites = [_usual(refs), _usual(refs, headcount=refs["directory"])] + cites[:3]
            for person, cite in itertools.product(people + [{"person_id": "p-00000000"}], cites):
                lead = _built(native, domain, person["person_id"], cite)
                world.submitted = None  # the grader reads one lead at a time, in the same world
                native.run.dispatch(world, "submit", {"slots": [lead]})
                passed, flagged = native.score.grade(task, world)["accepted"], gate.review([lead])
                assert not (passed and flagged), (case.ordinal, flagged, lead)
                accepted, held = accepted + passed, held + bool(flagged)
        errors += gate.errors
    assert accepted >= 60 and held > 20 * accepted and errors == 0  # 72 accepted of 34,710 built when written


def _script(native, fixture):
    """Model turns built only from what the campaign's tools return: the lookups for two shortlisted companies
    that list a buyer with a buyer role, a list whose second lead cites the directory for industry, and the
    same list with that citation corrected."""
    roles = fixture.brief["buyer_roles"]
    known = _looked_up(native, fixture, fixture.shortlist["candidate_domains"][:12])[3]
    (first, one, a), (second, two, b) = [
        (domain, next(person["person_id"] for person in people if person["title"] in roles), refs)
        for domain, (refs, people) in known.items() if any(person["title"] in roles for person in people)][:2]
    lookups = [call for domain in (first, second) for call in [
        {"name": "directory", "arguments": {"domain": domain}}, {"name": "people", "arguments": {"domain": domain}},
        *({"name": "read", "arguments": {"domain": domain, "kind": kind}} for kind in ("home", "about", "signal"))]]
    wrong = _built(native, second, two, _usual(b, industry=b["directory"]))
    return (lookups, [{"name": "submit", "arguments": {"slots": [_built(native, first, one, _usual(a)), wrong]}}],
            [{"name": "submit", "arguments": {"slots": [_built(native, first, one, _usual(a)),
                                                        _built(native, second, two, _usual(b))]}}])


@requires_real_harness
def test_pinned_campaign_runs_the_same_until_a_send_back_and_the_gateway_follows_it(monkeypatch):
    native = adapter.load_harness(REAL_HARNESS)
    case = ranked_cases.cases(True)[0]
    fixture = adapter.load_case(native, case.market, case.seed, bounded_actions=True, strict_schema=True)
    lookups, bad, good = _script(native, fixture)

    def run(turns, checks):
        exchanges, script = [], iter(turns)

        def provider(body):
            response = json.dumps({"model": MINI, "usage": {"prompt_tokens": 5, "completion_tokens": 2}, "choices": [{
                "finish_reason": "stop", "message": {"role": "assistant", "content": json.dumps({"calls": next(script)})}}]})
            exchanges.append({"id": f"eval-{len(exchanges)}", "request_sha256": ranked_campaign.digest(body),
                              "response_sha256": worker.sha256(response.encode()).hexdigest(),
                              "generation_id": f"gen-{len(exchanges)}", "response": response, "cost_microusd": 1})
            return json.loads(response)

        return adapter.run_case(fixture, MINI, provider, public_actions=True, checks=checks), exchanges

    plain, plain_exchanges = run([lookups, bad], None)
    shadow, shadow_exchanges = run([lookups, bad], "shadow")
    assert (plain["finish"], plain["submitted"]) == ("submitted", 2)
    assert _same(shadow) == _same(plain) and shadow_exchanges == plain_exchanges
    assert shadow["checks"]["attempts"] == [{"slots": 2, "rules": {"cite:kind": 1}}]

    fixed, fixed_exchanges = run([lookups, bad, good], "block")
    assert fixed["wire_sha256"][:2] == plain["wire_sha256"] and len(fixed["wire_sha256"]) == 3
    assert (fixed["finish"], fixed["submitted"]) == ("submitted", 2) and fixed["accepted"] >= plain["accepted"]
    assert fixed["checks"]["sent_back"] == 1 and fixed["checks"]["removed"] == 0
    stubborn, _ = run([lookups, bad, bad, bad], "block")
    # Leaving out the lead that broke a rule costs nothing: the grader had rejected it anyway.
    assert (stubborn["finish"], stubborn["submitted"], stubborn["accepted"]) == ("submitted", 1, plain["accepted"])
    assert stubborn["checks"]["sent_back"] == 2 and stubborn["checks"]["removed"] == 1

    # The worker's replay reproduces each arm only under that arm's own rule.
    assert _same(worker.replay(fixture, MINI, fixed_exchanges, public_actions=True, checks="block")) == _same(fixed)
    with pytest.raises(ValueError, match="ranked replay"):
        worker.replay(fixture, MINI, fixed_exchanges, public_actions=True)

    # The gateway derives the same third request, and only with the checks on.
    monkeypatch.setenv("LAB_ARENA_RANKED_HARNESS", str(REAL_HARNESS))
    history = [json.dumps({"calls": calls}) for calls in (lookups, bad)]
    assert gateway._ranked_wire_hash(case, MINI, history[:1], strict_schema=True) == fixed["wire_sha256"][1]
    assert gateway._ranked_wire_hash(case, MINI, history, "block", strict_schema=True) == fixed["wire_sha256"][2]
    with pytest.raises(ValueError, match="ranked_evaluation_already_terminal"):
        gateway._ranked_wire_hash(case, MINI, history, strict_schema=True)
    # The older schema is a different request at every turn.
    assert gateway._ranked_wire_hash(case, MINI, history, "block") != fixed["wire_sha256"][2]


@requires_real_harness
def test_worker_runs_both_arms_and_the_report_replays_each_under_its_own_rule(monkeypatch):
    native = adapter.load_harness(REAL_HARNESS)
    experiment = spec.load(spec.plan(submit_checks=True)[0])
    case = ranked_cases.cases(True)[0]
    lookups, bad, good = _script(native, adapter.load_case(native, case.market, case.seed, bounded_actions=True,
                                                            strict_schema=True))
    finished, scripts = [], {}
    objects = type("Objects", (dict,), {"put": dict.__setitem__, "get_bounded": lambda self, key, maximum: self[key]})()
    monkeypatch.setattr(worker.CollectionBroker, "usage", lambda broker: {
        "providers": {"openrouter": {"used": broker.turns, "inflight": 0}}, "settled_microusd": 25 * broker.turns,
        "reserved_or_uncertain_microusd": 0, "inflight_calls": 0})

    def routed(broker, index, body, timeout):
        response = {"model": MINI, "usage": {"prompt_tokens": 5, "completion_tokens": 2}, "choices": [{
            "finish_reason": "stop", "message": {"role": "assistant", "content": json.dumps(
                {"calls": scripts[broker.job["slot"]][index]})}}]}
        wire, raw = ranked_campaign.wire_bytes(body), json.dumps(response).encode()
        broker.record_exchange(f"eval-{index}", worker.sha256(wire).hexdigest(), worker.sha256(raw).hexdigest(),
                               200, 25, f"gen-{broker.job['slot']}-{index}", wire, raw)
        broker.turns = index + 1
        return response

    monkeypatch.setattr(worker.CollectionBroker, "ranked_evaluation_call", routed)

    def run(slot, turns):
        scripts[slot] = turns
        scenario, arm, _ = experiment.slots[slot]
        job = dict(job_id=f"job-{slot}-{len(finished)}", lease_token="lease", slot=slot, mode="live",
                   batch_id=experiment.batch_id, model=MINI, scenario_id=scenario["scenario_id"],
                   harness_commit=ranked_cases.HARNESS_COMMIT, price_microusd=0, budget_microusd=arm["budget_microusd"],
                   reward_rate_bps=13000, miner_hotkey="miner", owner_coldkey="owner")
        intake = SimpleNamespace(claim_pool=lambda *args, **kwargs: job, complete=lambda *args: finished.append(args))
        try:
            worker.execute(experiment, native, intake, None, objects, None, {},
                           lambda _: SimpleNamespace(coldkey="owner"), lambda: 1)
        except ValueError as exc:
            assert finished[-1][2] == "failed" and "canary did not produce a terminal submission" in str(exc)
        return dict(job, status=finished[-1][2], artifact_sha256=finished[-1][4])

    jobs = [run(0, [lookups, bad]), run(1, [lookups, bad, good])]
    assert [job["status"] for job in jobs] == ["accepted", "accepted"]
    report = worker.report_submit_checks(native, jobs, objects)
    assert report["both_canary_submissions_and_bills_verified"] is True and report["matched_cases_verified"] == 1
    control, checks = (report["on_matched_cases"][arm] for arm in ("control", "checks"))
    assert (control["accepted_leads"] + control["wrong_leads"], control["settled_microusd"]) == (2, 50)
    assert (checks["accepted_leads"] + checks["wrong_leads"], checks["settled_microusd"]) == (2, 75)
    assert checks["accepted_leads"] >= control["accepted_leads"] and control["wrong_leads"] >= 1
    for arm in ("control", "checks"):
        assert report["arms"][arm]["flagged_in_first_list"] == {"cite:kind": 1}
    assert (report["arms"]["control"]["sent_back"], report["arms"]["checks"]["sent_back"]) == (0, 1)
    # A job filed under the other arm's slot is refused.
    swapped = [dict(jobs[1], slot=0), dict(jobs[0], slot=1)]
    with pytest.raises(ValueError):
        worker.report_submit_checks(native, swapped, objects)
    # The checked canary stops answering after a send-back. The checks hand in the list they held, without the
    # lead that broke a rule, so the canary still ends in a submission and the rest of the roster can open.
    stopped = run(1, [lookups, bad, "no calls"])
    report = worker.report_submit_checks(native, [jobs[0], stopped], objects)
    assert stopped["status"] == "accepted" and report["both_canary_submissions_and_bills_verified"] is True
    assert report["arms"]["checks"]["finishes"] == {"invalid_actions": 1}
    assert (report["arms"]["checks"]["ended_with_a_list_held_back"], report["arms"]["checks"]["left_out"]) == (1, 1)
    control, checks = (report["on_matched_cases"][arm] for arm in ("control", "checks"))
    assert (checks["accepted_leads"], checks["wrong_leads"]) == (control["accepted_leads"], control["wrong_leads"] - 1)
    # The original loop gets no such help. Its canary can end without a list, as untuned Mini's Gate 0 v3 and v4
    # canaries did on RP-s1. That is a result of this study, so it settles and the roster still opens (as in v5).
    unsubmitted = run(0, [lookups, "no calls"])
    report = worker.report_submit_checks(native, [unsubmitted, jobs[1]], objects)
    assert unsubmitted["status"] == "accepted" and report["matched_cases_verified"] == 1
    assert report["both_canary_submissions_and_bills_verified"] is False
    assert report["arms"]["control"]["finishes"] == {"invalid_actions": 1}
    # A control slot that fails outright leaves its campaign without a verified pair.
    failed = dict(jobs[0], status="failed", artifact_sha256=None)
    report = worker.report_submit_checks(native, [failed, jobs[1]], objects)
    assert report["matched_cases_verified"] == 0
    assert report["ended_without_a_verified_result"] == {"control": ["RP-s1"], "checks": []}
    assert (report["checks_minus_control_counting_an_unverified_arm_as_no_leads"]["accepted_leads"]
            == report["arms"]["checks"]["accepted_leads"])


def test_qwen_submit_checks_roster_is_untuned_qwen_twice_per_campaign_on_2400s_budget():
    manifest, batch, slots = spec.plan(qwen_submit_checks=True)
    assert manifest["settings"]["cohort"] == "qwen_submit_checks_v1"
    assert manifest["settings"]["seconds_per_campaign"] == 2400
    assert manifest["settings"]["max_output_tokens"] == 8192
    assert [(arm["model"], arm["arm"], arm.get("checks")) for arm in manifest["arms"]] == [
        (ranked_campaign.QWEN27B, "control", None),
        (ranked_campaign.QWEN27B, "checks", "submit_checks_v1"),
    ]
    loaded = spec.load(manifest)
    assert loaded.batch_id == batch and loaded.routes == {ranked_campaign.QWEN27B: "deepinfra/fp8"}
    canary, first = preview("canary", qwen_submit_checks=True)
    remainder, later = preview("remainder", qwen_submit_checks=True)
    assert canary["slots"] + remainder["slots"] == slots
    assert canary["scope"] == "ranked-prospecting-qwen-submit-checks-v1-canary"
    assert (first["selected_slots"], first["maximum_inference_microusd"]) == (2, 2_000_000)
    assert (later["selected_slots"], later["maximum_inference_microusd"]) == (70, 70_000_000)
    registration = Path(__file__).resolve().parents[2].joinpath(
        "scripts", "909-luna-icp-ranked-and-qwen-submit-checks.sql").read_text(encoding="utf-8")
    assert registration.count(batch) == 2
    assert registration.count(first["scope_sha256"]) == registration.count(later["scope_sha256"]) == 2
