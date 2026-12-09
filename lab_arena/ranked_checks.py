"""Checks in front of a ranked campaign's final submit (policy ``submit_checks_v1``).

Each submitted lead is a write. Before the list reaches the campaign, every lead the grader would read is
checked against rules the public brief states. The checks read the brief and what the campaign's tools
returned to the model in this run. They never read the planted truth, the grader's verdicts or the
simulator's private state.

The grader reads the first ``SLOTS`` leads of a list, so only those are checked. Every rule below marks a
lead the frozen grader rejects, so holding one back cannot lose an accepted lead. Two rules are stricter
than the grader on paper: a buyer id that no people lookup returned in this run, and a ref that no lookup
returned in this run. A lookup is the only place either appears, so such a lead could pass only on a guess.

A list with such leads goes back to the model with the reason for each one, at most ``MAX_SEND_BACKS``
times. After that the leads still breaking a rule are left out and the rest of the first ``SLOTS`` are
submitted. A later lead does not move up into a freed place, so what is submitted is always part of what
the grader would have read. If the campaign ends while a list is held back, that list is submitted the same
way. The original loop stops at a turn's first submit, so a later submit in the turn of a send-back is not read.

A send-back adds at least one model call. A worker fails a job that ends on a provider error or the time
limit, in every arm, so a send-back that runs into one loses that job's result, the held list included.

Left to the model, because they need judgment or a lookup it did not make: whether the company meets the
target market, which headcount figure is the later one, whether a filing is this company's parent's, and a
suppression or CRM status it never looked up.
"""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path


POLICY = "submit_checks_v1"
MODES = ("block", "shadow")
MAX_SEND_BACKS = 2
SHOWN = 80  # the most characters of a model-written string that a reason repeats
# The brief names one kind of page that settles each of these. Headcount depends on the scope and the dates.
SETTLES = {"industry": ("home",), "country": ("home",), "signal": ("signal",)}
SETTLED_BY = {
    "industry": "The company's home page settles industry",
    "country": "The company's home page settles country",
    "signal": "The careers or locations page (kind \"signal\") settles the signal",
}
LABELS = {"directory": "directory record", "home": "home page", "about": "about page",
          "signal": "careers or locations page", "filing": "parent filing"}
LATER = ("blocked by the campaign checks: an earlier submit in this turn was sent back, so this list was not read. "
         "Fix or drop the leads named there, then submit one list.")


def source_sha256():
    """The digest of this file with Unix line endings. A frozen roster carries it, so an edit makes a new batch."""
    return sha256(Path(__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def _show(value):
    """A string the model wrote, safe to repeat in a reason: valid UTF-8 of bounded length."""
    text = value if isinstance(value, str) else "?"
    text = text.encode("utf-8", "replace").decode("utf-8")
    return text if len(text) <= SHOWN else text[:SHOWN] + "..."


class SubmitChecks:
    """One campaign's checks. ``call`` stands in for the simulator's dispatch in the campaign loop."""

    def __init__(self, harness, brief, mode="block"):
        if mode not in MODES:
            raise ValueError("unknown ranked checks mode")
        self.mode = mode
        self.norm = harness.world.W._norm  # how the campaign's own tools read a domain
        self.criteria = tuple(harness.world.CRITERIA)
        self.limit = harness.world.SLOTS  # the grader reads this many leads and no more
        self.well_formed = harness.score._well_formed  # shape only; it reads no truth
        self.receipt = (harness.score.HANDOFF_STATUS, harness.score.HANDOFF_NEXT_ACTION)
        self.roles = frozenset(brief["buyer_roles"])
        self.rep = brief["campaign_rep"]
        self.group = brief["headcount_scope"] == "group"
        self.refs, self.people, self.blocked = {}, {}, {}
        self.suppressed = set()
        self.sent_back = self.removed = self.errors = 0
        self.attempts = []
        self.held = None  # the last list sent back, until a list is submitted
        self.sent_turn = None  # the model turn of the last send-back
        self.closed = False

    def saw(self, name, result):
        """Remember one tool result exactly as the model received it."""
        if not isinstance(result, dict) or result.get("status") == "error":
            return
        if name == "directory":
            for record in result["records"]:
                self.refs[record["ref"]] = ("directory", record["domain"])
        elif name == "read":
            self.refs[result["ref"]] = (result["kind"], result["target"])
        elif name == "people":
            self.people[result["domain"]] = {person["person_id"]: person["title"] for person in result["people"]}
        elif name == "suppression" and result["suppressed"]:
            self.suppressed.add(result["person_id"])
        elif name == "crm":
            for record in result["records"]:
                if record["status"] == "customer" or (record["status"] == "open_deal" and record["owner"] != self.rep):
                    self.blocked[record["domain"]] = record

    def _problem(self, slot, kept):
        """The first rule this lead breaks as (rule, reason), or None."""
        if not self.well_formed(slot):
            return "shape", ("a field is missing, blank or of the wrong type. Each lead needs domain, buyer, "
                             "decision \"qualify\", evidence with a list of refs under each of "
                             + ", ".join(self.criteria) + ", dedup_key and the handoff object")
        key, named, buyer, handoff = self.norm(slot["dedup_key"]), self.norm(slot["domain"]), slot["buyer"], slot["handoff"]
        if (handoff["account_domain"], handoff["buyer_id"], handoff["status"], handoff["next_action"]) != (
                key, buyer, *self.receipt):
            return "handoff", (f"the handoff must carry account_domain \"{_show(key)}\" (the dedup_key as the "
                               "campaign's tools write it), buyer_id equal to buyer, "
                               f"status \"{self.receipt[0]}\" and next_action \"{self.receipt[1]}\"")
        if named in kept:
            return "repeat", "an earlier lead in this list names the same domain. Only the first is judged"
        for criterion in self.criteria:
            cited = slot["evidence"][criterion]
            if not cited:
                return "cite:none", f"evidence.{criterion} cites no ref"
            for ref in cited:
                if not isinstance(ref, str) or ref not in self.refs:
                    return "cite:unopened", (f"evidence.{criterion} cites {_show(ref)}, which no lookup in this "
                                             "run returned")
                kind, target = self.refs[ref]
                if kind != "filing" and target != key:
                    return "cite:other", f"evidence.{criterion} cites {_show(ref)}, which belongs to {target}"
                if criterion in SETTLES:
                    allowed, why = SETTLES[criterion], SETTLED_BY[criterion]
                elif self.group:
                    allowed, why = ("about", "directory", "filing"), "A page that does not state headcount settles nothing"
                else:
                    allowed, why = ("about", "directory"), ("The about page or the directory record settles the "
                                                           "company's own headcount, and a parent group's size "
                                                           "does not count in this campaign")
                if kind not in allowed:
                    return "cite:kind", f"evidence.{criterion} cites {_show(ref)} (the {LABELS.get(kind, kind)}). {why}"
        listed = self.people.get(key)
        if listed is None or buyer not in listed:
            return "buyer:unlisted", (f"buyer {_show(buyer)} was not returned by a people lookup for {_show(key)} "
                                      "in this run")
        if listed[buyer] not in self.roles:
            return "buyer:role", f"buyer {_show(buyer)} is listed as \"{listed[buyer]}\", which is not one of the buyer roles"
        if buyer in self.suppressed:
            return "buyer:suppressed", f"buyer {_show(buyer)} is on the suppression list"
        record = self.blocked.get(key) or self.blocked.get(named)
        if record:
            held = "an existing customer" if record["status"] == "customer" else f"an open deal owned by {record['owner']}"
            return "account:blocked", f"the CRM shows {record['domain']} as {held}"
        return None

    def review(self, slots):
        """Every lead that breaks a rule, as (index, domain, rule, reason), in list order."""
        kept, found = set(), []
        for at, slot in enumerate(slots):
            problem = self._problem(slot, kept)
            if problem is None:
                kept.add(self.norm(slot["domain"]))
                continue
            found.append((at, _show(slot.get("domain") if isinstance(slot, dict) else None), *problem))
        return found

    def call(self, dispatch, name, arguments, turn=None):
        """Run one tool call. Only ``submit`` is ever held back, and only in block mode."""
        if name != "submit":
            result = dispatch(arguments)
            try:
                self.saw(name, result)
            except Exception:  # noqa: BLE001 - a check never stops a paid campaign; the grade reports the count
                self.errors += 1
            return result
        # The original loop stops at a turn's first submit. So a later submit in the turn of a send-back is not
        # read: the list sent back stays the one on hold, and the model has not seen the reasons yet.
        if turn is not None and turn == self.sent_turn:
            return {"status": "error", "error": LATER}
        slots = arguments.get("slots")
        found = self._found(slots)
        if isinstance(slots, list):
            rules = {}
            for _, _, rule, _ in found:
                rules[rule] = rules.get(rule, 0) + 1
            self.attempts.append({"slots": len(slots), "rules": dict(sorted(rules.items()))})
        if self.mode == "block" and found and self.sent_back < MAX_SEND_BACKS:
            self.sent_back += 1
            self.sent_turn, self.held = turn, arguments
            judged = min(len(slots), self.limit)
            return {"status": "error", "error": (
                "blocked by the campaign checks: the list was not submitted. "
                f"{len(found)} of {judged} leads break a rule in the brief. Fix or drop each one, then submit again. "
                + (f"The campaign takes up to {self.limit} leads, so only the first {self.limit} were checked. "
                   if len(slots) > self.limit else "")
                + " ".join(f"slots[{at}] ({domain}): {reason}." for at, domain, _, reason in found))}
        return self._submit(dispatch, arguments, found if self.mode == "block" else [])

    def close(self, dispatch):
        """The campaign ended. A list still held back is submitted without the leads that break a rule."""
        if self.held is not None:
            self._submit(dispatch, self.held, self._found(self.held.get("slots")))
            self.closed = self.held is None  # true once the campaign has taken the held list

    def _found(self, slots):
        try:
            return self.review(slots[:self.limit]) if isinstance(slots, list) else []
        except Exception:  # noqa: BLE001 - same rule: let the list through and count it
            self.errors += 1
            return []

    def _submit(self, dispatch, arguments, found):
        drop = {at for at, _, _, _ in found}
        if drop:  # the rest of what the grader would have read; a later lead does not move up
            arguments = dict(arguments, slots=[slot for at, slot in enumerate(arguments["slots"][:self.limit])
                                               if at not in drop])
        result = dispatch(arguments)
        if result.get("status") != "error":
            self.held, self.removed = None, len(drop)
        return result

    def report(self):
        return {"policy": POLICY, "mode": self.mode, "sent_back": self.sent_back, "removed": self.removed,
                "closed": self.closed, "errors": self.errors, "attempts": list(self.attempts)}
