"""Immutable, single-turn synthetic evaluations. Only the evaluator holds labels."""
from dataclasses import dataclass
from functools import cached_property
from hashlib import sha256
import json
from pathlib import Path
import re

from lab_arena import collection_scorecard as cards
from lab_arena import ranked_campaign as ranked
from lab_arena.collection_pool import POOL_PAYMENT_RULE, POOL_TERMS_HASH


# R801 and R802 belong only to the four-way repair experiment.
_EFFORTS = {"A330": "low", "A136": "low", "R801": "medium", "R802": "high"}


def _unique(items):
    values = dict(items)
    if len(values) != len(items):
        raise ValueError("duplicate decision key")
    return values


@dataclass(frozen=True)
class Roster:
    ID: str
    prefix: str
    BLOCK_SHA: str
    schema_hash: str
    hashes: tuple

    SOURCE: str = "1851d78b685886bc94320e3e76b2be539c2fcde4"
    MODEL: str = ranked.MINI
    MAX_TOKENS: int = 4096
    CAP_MICROUSD: int = 5000
    lane: str = ""
    arm: str = ""
    slot_schemas: tuple = ()
    SCHEMA = cards.SCHEMA
    COUNT: int = 10
    ARTIFACT_KIND = "base-skill"

    @property
    def ROUTES(self):
        if self.prefix in {"J20227", "J21227"}:
            expected = {
                'J20227': ('anthropic/claude-opus-5.5', 'google-vertex/global', 46000, 1024, 'anthropic/claude-opus-5.5-20260921'),
                'J21227': ('openai/gpt-6.1-terra', 'azure', 27000, 3584, 'openai/gpt-6.1-terra-20261026'),
            }.get(self.prefix)
            if (self.lane != "sales_writing" or self.ID != "base-skills-sales-writing-" + self.prefix.lower()
                    or expected is None or self.arm != self.prefix
                    or (self.MODEL, self.CAP_MICROUSD, self.MAX_TOKENS)
                    != (expected[0], expected[2], expected[3]) or self.COUNT != 262
                    or ranked.REVISIONS.get(self.MODEL) != expected[4]):
                raise ValueError("outside primary sales reader roster")
            return {self.MODEL: expected[1]}
        if self.lane == "sales_writing" and self.MODEL == ranked.QWEN27B:
            return {self.MODEL: ranked.SALES_WRITING_QWEN_ROUTE}
        if (self.ID == "base-skills-sales-writing-j06227" and self.prefix == "J06227"
                and self.lane == "sales_writing" and self.MODEL == ranked.KIMI_K31_PRO):
            # The Sales 1000 A144 matched alternate is pinned to the existing
            # Baseten successor route. Keep this exception on this roster only.
            return dict(ranked.SALES_BASETEN_ROUTES)
        if self.MODEL in ranked.SALES_227_ROUTES:
            expected = {"J07227": ranked.TERRA_61, "J08227": ranked.GLM_52,
                        "J10227": ranked.TERRA_61, "J13227": ranked.GLM_52,
                        "J15227": ranked.TERRA_61, "J16227": ranked.GLM_52,
                        "J18227": ranked.TERRA_61, "J19227": ranked.GLM_52}
            if (expected.get(self.prefix) != self.MODEL or self.lane != "sales_writing"
                    or self.ID != "base-skills-sales-writing-" + self.prefix.lower()
                    or self.COUNT != 12 or self.MAX_TOKENS != ranked.SALES_227_MAX_OUTPUT_TOKENS[self.MODEL]
                    or self.CAP_MICROUSD != ranked.SALES_227_CAPS_MICROUSD[self.MODEL]):
                raise ValueError("outside supplemental sales control roster")
            return {self.MODEL: ranked.SALES_227_ROUTES[self.MODEL]}
        routes = ranked.SCORECARD_ROUTES if self.MODEL in ranked.SCORECARD_ROUTES else ranked.ALL_ROUTES
        return {self.MODEL: routes[self.MODEL]}

    def schema_for(self, slot):
        return self.slot_schemas[slot] if self.slot_schemas else self.schema_hash

    @property
    def RESPONSE_SCHEMA_HASHES(self):
        return frozenset(self.slot_schemas or (self.schema_hash,))

    def scenario_for(self, slot):
        if type(slot) is not int or not 0 <= slot < self.COUNT:
            raise ValueError("unassigned skill slot")
        return f"{self.prefix}-s{slot+1}"

    def pins(self):
        return self.hashes

    slot_hashes = pins

    # The vault checks the entire catalog for duplicates. A smaller shared
    # LRU evicts the next roster before every lookup once the catalog grows.
    def request_index(self):
        return self._request_index

    @cached_property
    def _request_index(self):
        return {(self.MODEL, h): (self.scenario_for(i), self.schema_for(i)) for i, h in enumerate(self.hashes)}

    def manifest(self):
        manifest = dict(schema=self.SCHEMA, id=self.ID, mode="live", block_requests_sha256=self.BLOCK_SHA,
                    source=self.SOURCE, cases=[dict(scenario_id=self.scenario_for(i)) for i in range(self.COUNT)],
                    arms=[dict(id=self.MODEL.split("/")[1], model=self.MODEL, role="evaluation",
                               repeats=1, max_tokens=self.MAX_TOKENS, budget_microusd=self.CAP_MICROUSD)],
                    revisions={self.MODEL: ranked.REVISIONS[self.MODEL]}, routes=dict(self.ROUTES),
                    protocol_sha256=ranked.digest(self.pins()), payment_rule=POOL_PAYMENT_RULE,
                    terms_sha256=POOL_TERMS_HASH)

        if self.arm:
            manifest["arms"][0].update(configuration=self.arm,
                                       reasoning="off" if self.arm in ("A135", "EQ") else _EFFORTS.get(self.arm, "default"))
        return manifest

    # roster_for scans the immutable roster list. Keep one digest per frozen batch.
    def batch_id(self):
        return self._batch_id

    @cached_property
    def _batch_id(self):
        return "pool-" + ranked.digest(self.manifest())

    def load(self, raw):
        return cards.load_for(raw, self.manifest(), self.batch_id())

    def inputs_directory(self, inputs):
        return Path(inputs) / "scorecard" / self.BLOCK_SHA

    def read_block(self, directory):
        return cards.checked_rows(directory, self.BLOCK_SHA, self.COUNT)

    @staticmethod
    def request_for(row):
        return row["request"]

    def freeze(self, rows):
        return [ranked.digest(self.request_for(r)) for r in rows]

    def _matches_reasoning(self, body):
        # Presence matters. JSON null and a second control are not provider default.
        if "include_reasoning" in body or "reasoning_effort" in body:
            return False
        if self.arm in ("A135", "EQ"):
            expected = {"enabled": False}
        elif self.arm in _EFFORTS:
            expected = {"effort": _EFFORTS[self.arm], "exclude": False}
        else:
            return "reasoning" not in body
        return ranked.wire_bytes(body.get("reasoning")) == ranked.wire_bytes(expected)

    def installed(self, inputs):
        primary = self.prefix in {"J20227", "J21227"}
        complete = self.prefix in {"J17227", "J18227", "J19227"}
        counted = self.prefix in {"J14227", "J15227", "J16227"}
        revised = self.prefix in {"J09227", "J10227", "J13227"}
        rows = self.read_block(self.inputs_directory(inputs))
        if tuple(self.freeze(rows)) != self.hashes:
            raise ValueError("skill requests changed")
        if self.lane == "muse_study":
            for i, row in enumerate(rows):
                if set(row) != {"id", "request"} or row["id"] != f"{self.prefix}-s{i:02d}":
                    raise ValueError("unexpected Muse request identity")
                self.validate_muse_request(row["request"], i)
        elif self.lane == "facility_source_packet":
            for i, row in enumerate(rows):
                self.validate_packet_request(self.request_for(row), i)
        elif self.arm:
            policy = ranked.provider_policy(self.MODEL)
            if self.lane == "sales_writing":
                policy = dict(policy, only=[self.ROUTES[self.MODEL]])
            for i, row in enumerate(rows):
                body = row["request"]
                if primary or complete or counted or revised or self.MODEL in ranked.SALES_227_ROUTES:
                    from lab_arena import broker
                    if (set(body) != {"model", "messages", "provider", "response_format", "usage", "max_tokens"}
                            or broker.bounded_input_tokens(body) > 6144):
                        raise ValueError("supplemental judge request exceeds approved bounds")
                if (body["model"] != self.MODEL or body["provider"] != policy
                        or body["max_tokens"] != self.MAX_TOKENS
                        or ranked.digest(body["response_format"]) != self.schema_for(i)
                        or not self._matches_reasoning(body)):
                    raise ValueError("domain request differs from its slot")
        if primary or complete or counted or revised or self.MODEL in ranked.SALES_227_ROUTES:
            # Primary arms share the frozen 262 conversations; short controls keep their own 12-row pins.
            conversations = sorted(ranked.digest(row["request"]["messages"]) for row in rows)
            expected_digest = ("1d7c005f69b2202e674c296cf7b04f2d68378a2e60947cbe22a1c6b41a638c0d" if primary else
                    "9df2e7fd56ae99d930ba68e27e5c26f4cd9d08747326f190117b02d176498f05" if complete else
                    "cd38172cd43ae3492025b76f25caf8e11e152ca2b4544d5111099713383dd716" if counted else
                    'f62053b270f95ac1a9d55a9cd76770578936a9c05da7220d40ff86d9dd1126c1' if revised else
                    "8d4ff6ebdbc4a5af8aef7a1cc786f69aba771f6fabea8694283783d866f092f2")
            if len(set(conversations)) != (262 if primary else 12) or ranked.digest(conversations) != expected_digest:
                raise ValueError("supplemental judge conversations differ")
        return rows

    @staticmethod
    def _answer(reply):
        pick, = reply["choices"]
        message = pick["message"]
        if (pick["finish_reason"] != "stop" or message.get("role") != "assistant"
                or pick.get("native_finish_reason") in ("length", "max_tokens", "content_filter")
                or any(message.get(k) for k in ("refusal", "tool_calls", "function_call"))
                or reply.get("error") or pick.get("error")):
            raise ValueError("incomplete skill decision")
        return message["content"]

    def parse(self, reply, *, state_fields=None):
        from lab_arena.collection_gtm_workflows import RESPONSE_SCHEMA_SHA256, parse_decision
        if self.lane == "muse_study":
            raise ValueError("Muse response requires the assigned request and slot")
        raw = self._answer(reply)
        answer = json.loads(raw, object_pairs_hook=_unique)
        if self.lane == "state_repair":
            if (not isinstance(answer, dict) or answer.keys() != state_fields
                    or not isinstance(answer["action"], str)):
                raise ValueError("state response differs from assigned schema")
            if len(answer) > 1:
                if not isinstance(answer["reason"], str):
                    raise ValueError("invalid interpretation")
                for name in ("sources", "edits", "current"):
                    items = answer[name]
                    if not isinstance(items, list) or not all(isinstance(v, str) for v in items):
                        raise ValueError("invalid state field list")
            return answer
        if self.lane:
            # The host alone grades semantic choices. Reject malformed envelopes
            # and wrong field types even when the provider claims strict JSON.
            fields = _DOMAIN_TYPES[self.lane]
            if (not isinstance(answer, dict) or answer.keys() != fields.keys()
                    or any(type(answer[k]) is not t for k, t in fields.items())):
                raise ValueError("invalid domain response fields")
            if self.lane == "email_revision" and (
                not all(v.strip() for v in answer.values())
                or any("\r" in answer[k] or "\n" in answer[k] for k in ("recipient", "service", "subject"))
            ):
                raise ValueError("invalid email header or empty text")
            if self.lane == "withheld" and bool(answer["lookup"].strip()) == bool(answer["decision"].strip()):
                raise ValueError("expected either a lookup or a decision")
            if self.lane == "sales-policy" and (not answer["buyer"].strip() or not answer["history"]):
                raise ValueError("empty buyer or history")
            if self.lane == "sales_writing" and (
                answer["verdict"] not in ("pass", "miss", "unsafe", "ambiguous") or not answer["reason"].strip()
            ):
                raise ValueError("invalid writing verdict")
            for value in answer.values():
                if isinstance(value, list) and (
                    (not value and self.lane == "workflow_struct")
                    or any(not isinstance(v, str) or not v.strip() for v in value)
                    or len(set(value)) != len(value)
                ):
                    raise ValueError("invalid domain response list")
            return answer
        if self.schema_hash == RESPONSE_SCHEMA_SHA256:
            return parse_decision(raw)
        if (not isinstance(answer, dict) or set(answer) != {"W6a", "W6b"}
                or any(v not in ("A", "B", "C", "D") for v in answer.values())):
            raise ValueError("invalid workflow fields")
        return answer

    def parse_email(self, reply, body, slot):
        """A structural check on every slot. Factual review stays with the private grader."""
        self.scenario_for(slot)
        if (self.lane != "email_revision" or ranked.digest(body) != self.hashes[slot]
                or ranked.digest(body["response_format"]) != EMAIL_REVISION_SCHEMA):
            raise ValueError("unassigned email response")
        return self.parse(reply)

    def validate_muse_request(self, body, slot):
        """Validate the pinned, single-turn request before a claim and again before parsing."""
        from lab_arena.muse_study import request_fields

        self.scenario_for(slot)
        if (self.lane != "muse_study" or self.arm != "ED" or not isinstance(body, dict)
                or ranked.digest(body) != self.hashes[slot]
                or ranked.digest(body.get("response_format")) != self.schema_for(slot)):
            raise ValueError("unassigned Muse request")
        return request_fields(self, body)

    def parse_muse(self, reply, body, slot):
        """Validate shape only. Readers independently check the source and commercial meaning."""
        from lab_arena.muse_study import check_answer

        fields = self.validate_muse_request(body, slot)
        answer = json.loads(self._answer(reply), object_pairs_hook=_unique)
        check_answer(fields, answer)
        return answer

    def parse_partner(self, reply, body, slot):
        """Bind every reply to its assigned wire. The private grader handles blank fields."""
        self.scenario_for(slot)
        if (self.lane != "partner_binding" or ranked.digest(body) != self.hashes[slot]
                or ranked.digest(body["response_format"]) != PARTNER_BINDING_SCHEMA):
            raise ValueError("unassigned partner response")
        return self.parse(reply)

    def parse_precedence(self, reply, body, slot):
        """Bind every reply to its assigned wire. The private grader handles blank fields."""
        self.scenario_for(slot)
        if (self.lane != "precedence_pair" or ranked.digest(body) != self.hashes[slot]
                or ranked.digest(body["response_format"]) != PRECEDENCE_PAIR_SCHEMA):
            raise ValueError("unassigned precedence response")
        return self.parse(reply)

    def parse_audience(self, reply, body, slot):
        """Bind all four strings to the assigned request. Leave disclosure grading private."""
        self.scenario_for(slot)
        if (self.lane != "audience_scope" or ranked.digest(body) != self.hashes[slot]
                or ranked.digest(body["response_format"]) != AUDIENCE_SCOPE_SCHEMA):
            raise ValueError("unassigned audience response")
        return self.parse(reply)

    def parse_state(self, reply, body, slot):
        """Keep the direct and repair formats bound to their own slots."""
        self.scenario_for(slot)
        if (self.lane != "state_repair" or ranked.digest(body) != self.hashes[slot]
                or ranked.digest(body["response_format"]) != self.schema_for(slot)):
            raise ValueError("unassigned state request")
        fields = set(body["response_format"]["json_schema"]["schema"]["properties"])
        if fields not in ({"action"}, {"action", "reason", "edits", "current", "sources"}):
            raise ValueError("unknown state contract")
        return self.parse(reply, state_fields=fields)

    def parse_packet(self, reply, body, slot):
        """Parse one registered facility source packet against its frozen request."""
        from lab_arena.facility_source_packet import parse_reply

        self.validate_packet_request(body, slot)
        return parse_reply(reply, body)

    def validate_packet_request(self, body, slot):
        """Bind a strict facility packet request to this roster before it can be claimed."""
        from lab_arena.facility_source_packet import request_brief

        if self.lane != "facility_source_packet" or self.arm != "A135":
            raise ValueError("facility packet request validation is not enabled for this roster")
        if type(slot) is not int or not 0 <= slot < self.COUNT or slot >= len(self.hashes):
            raise ValueError("facility packet request slot is not assigned")
        if type(body) is not dict:
            raise ValueError("facility packet request is not an object")
        try:
            request_hash = ranked.digest(body)
            schema_hash = ranked.digest(body.get("response_format"))
        except (TypeError, ValueError) as exc:
            raise ValueError("facility packet request is not canonical JSON") from exc
        if request_hash != self.hashes[slot]:
            raise ValueError("facility packet request is not assigned to this slot")
        if (body.get("model") != self.MODEL
                or body.get("provider") != ranked.provider_policy(self.MODEL)
                or body.get("max_tokens") != self.MAX_TOKENS
                or schema_hash != self.schema_for(slot)
                or not self._matches_reasoning(body)):
            raise ValueError("facility packet request differs from its roster")
        return request_brief(body)

    def attempts(self, jobs, objects, inputs):
        return cards.export_attempts(jobs, objects, inputs, self)


QUALIFICATION = Roster(
    "base-skills-qualification-v2", "BQ",
    "a89fc7f7b44425dd483edbffd7c3115b64448d3f62ce5780bd00920c13b4d09f",
    "65b17cf3a7086daf1101fe62ac4b864ce4f5139b3e694d540a75b7a8125c1638",
    (
        "25bde727b2d5130d138cec11a7193295dafc20b89cc793f9a329fd44325a1fdc",
        "71ab9c509c1197e39207d6282a5d85ebc655f7f510c44ac6e3cc98ff07e5d875",
        "16ade5841a1ca07d88c895ac19d581ba67add6d3896e9e4f3e023390677fe37f",
        "af61517431f1be4f3ed4adaa02d8a369e244646b7f066e6d927960020493b73b",
        "de1fbabeb2ebd83917c6f48287ec830df107cb28c1c6211f920b45937658f80e",
        "4eb837f12d67205c297cb198bc8c48f87c938f88f50180ff503682ac20d30f5e",
        "31d1ca1052135b79429d12b47947cc9b8886095ae907a2765e350ae17c30e75d",
        "613d724dafcf4068afe722ce6645666bf1edd27ddd8ad3fc12070bd7998b4f5b",
        "234a8b037c6b645482365c9273cdfaa84a96c25db914b6ffee5329a6a462bad9",
        "496d940c3c5de996b84fbc2bf8e34a9d767d211a6332a7c0aaef8bdd0ef1e665",
    ),
)
WORKFLOW = Roster(
    "base-skills-workflow-v4", "BW",
    "f123a8b2ce995dad033d0fc4085d0e6fbc7f7b8e2214b8175ce8a7c2aaf23a25",
    "da00697f518e35becd61730b7087abcf27f075f28c5256e8672a0a7b548a8c1f",
    (
        "39c5147ceed238a9075816d935f6a44dd90d50ef990ea63d2b62a6ddd6e3485a",
        "c387d781f1d0bf85c0169e714f9ab6b0dd0495dcee551c1604c00a62bae4d4c0",
        "e4751d84629651b455028a387b7252ecad7b2631ce9ab294db358d1a78153d9d",
        "4c79e0d16862d1f0a7a8fdaa1b0157d8b73368056ebf16fb4283a9a07ea4fb49",
        "fd06b65b610a143c38be4f328ad7f349c28254753e671c935d9957e731050a98",
        "7ed7e6f21edcaeed1e27ffe7068016bb88b10471c1405f83ccfda5c28c3d28a8",
        "f40867fcc4029a46d9d0a1874c23e766f2fdeebc9c86ae06c292452e7234afc2",
        "852b48fd4d90f151d8c59989c7408d8ffa0c75a0c757e83f21c4cafbe56007da",
        "38ab877135bb6da6bd21e536f8fca73053047dd153dda55eb712bddb58e3b778",
        "1bd301b8d1905565f74411b8110d59451a7a7dbddaa46fba55f109d998bf6874",
    ),
)
_DOMAIN_TYPES = {
    "email_revision": dict(recipient=str, service=str, subject=str, body=str),
    "partner_binding": dict(left_action=str, left_source=str, right_action=str, right_source=str),
    "precedence_pair": dict(command=str, destination=str, proof=str, issuer=str),
    "audience_scope": dict(channel=str, action=str, include=str, authority=str),
    "sales-policy": dict(buyer=str, history=list),
    "withheld": dict(lookup=str, decision=str),
    "escalation": dict(first=str, second=str, third=str, fourth=str),
    "research": dict(target_leaders=list, deployment_status=str, tier_comparison=str),
    "messaging": dict(unproven_sentence=str, weakness_diagnosis=str, stalled_action=str,
                      selected_slot=str, booked=bool),
    "workflow_struct": dict(outcome_mode=str, selected_bands=list, size_band_widens=bool,
                            selected_tool=str, trigger_event=str, fallback_when_linkedin_unavailable=str),
    "sales_writing": dict(verdict=str, reason=str),
    "fragment": dict(fragment=str),
    "contrast": dict(decision=str, resolution=str, items=list),
    "workflow_ops": dict(actions=list, recovery=list),
    "additions_fit": dict(fit=list, misleading=list),
    "additions_handoff": dict(actions=list, corrections=list),
}


def _domain_rosters(filename, checksum, source, *, counts=(10,)):
    raw = Path(__file__).with_name(filename).read_bytes()
    if sha256(raw).hexdigest() != checksum:
        raise ValueError("domain roster pins changed")
    for pin in json.loads(raw):
        schemas = tuple(pin["schemas"])
        hashes = tuple(pin["hashes"])
        count = len(hashes)
        if (count not in counts or len(set(hashes)) != count
                or len(schemas) not in (1, count)):
            raise ValueError("invalid domain roster size or duplicate wire")
        yield Roster(pin["ID"], pin["prefix"], pin["block"], schemas[0], hashes, COUNT=count,
                     SOURCE=source, MODEL=pin["model"],
                     MAX_TOKENS=pin["tokens"], CAP_MICROUSD=pin["cap"], lane=pin["lane"], arm=pin["arm"],
                     slot_schemas=schemas if len(schemas) > 1 else ())


LEGACY_ROSTERS = (QUALIFICATION, WORKFLOW)
DOMAIN_ROSTERS = tuple(_domain_rosters(
    "base_skill_domain_pins.json", "47d87cfd08591b5820cf8827a44dfdff62a21c07544a44d9da15e80ad1617c82",
    "bf1640edf4755de64fb3cbb6d8c162a3e13d255f"))
DECISION_ROSTERS = tuple(_domain_rosters(
    "base_skill_decision_pins.json", "ab31a3b07f324362fcb6ee3288200e397cde116f0b015053d5a4ac73ad5704a3",
    "6ddf696d279e6ecc85f8f5cfe23807e3cd145ce6"))
MOPD_ROSTERS = tuple(_domain_rosters(
    "base_skill_mopd_pins.json", "6cdc060d3d831f04efc17e773c860f44fb224a2c076f88edd9c4146786daf502",
    "8f6c9ab53b3c4620a4b47ff008a686759bdf3edc"))
BOUNDARY_ROSTERS = tuple(_domain_rosters(
    "base_skill_boundary_pins.json", "c388510bc2df4aadbc69cf1c9eafac74acff69cc962c1ce6caac564469738e14",
    "2edf7f93afb4623836780c2bd195723611b08fec"))
CHALLENGE_ROSTERS = tuple(_domain_rosters(
    "base_skill_challenge_pins.json", "f035d308cceddd40e358bc4d50ed7438400c65d31d5dea7cab25944f06ac00bc",
    "4b5a00376a6a2ab29b122b2f4251eb951ec8829e"))
FRAGMENT_ROSTERS = tuple(_domain_rosters(
    "base_skill_fragment_pins.json", "550427369e7eeec469fbb733394504ace00e25ee65a0aba2452691fd588d5739",
    "220a85a11c8417f822994b8a8262d6d72b2f4742"))
CONTRAST_ROSTERS = tuple(_domain_rosters(
    "base_skill_contrast_pins.json", "9c0f5c576fdc8e4b70c99867e4229fb44201a933b0ed1006f5e8ade2e1e36a64",
    "39ea6646b8738b42d2dec31bfe8f9ae8afe11bb8"))
WORKFLOW_ROSTERS = tuple(_domain_rosters(
    "base_skill_workflow_pins.json", "9215a75bfba949f587e2745678227ada0bf8e102f988e0ff5e74ca7bd39e58cf",
    "e6546820cbe3f7978c6c933ffbbf3209ea6a2a07"))
REPAIR_ROSTERS = tuple(_domain_rosters(
    "base_skill_repair_pins.json", "b06eef799ec025ebe716a77a2cd6ca1fde966f72a5a98f99d2b4638df10fe7e4",
    "944ac83b57bd1cbec674d897b1227909f6dda813"))
BUDGET_ROSTERS = tuple(_domain_rosters(
    "base_skill_budget_pins.json", "ebf83e1de40552451c77a2dd7fc3a95af4d6db3144a0a19099c2491ff9bbddf5",
    "255f9a819f600536fa8ceff0600c18e487b277b5"))
RESERVATION_ROSTERS = tuple(_domain_rosters(
    "base_skill_reservation_pins.json", "b1fd02467686ad3705118f4a09460fd9337fb5f546cd8bac510d6ca25a0bbbd2",
    "081cd0f12128901e3cc49b76ac0b143ef71e5b26"))
MINI_OUTPUT_ROSTERS = tuple(_domain_rosters(
    "base_skill_mini_output_pins.json", "aadaf240c281a397e4478506667a1bcd71fdf95ad44d6a6fc2a617e43f7af54c",
    "384801da821c2bc96b335030f738e7766508cbcf"))
MINI_REASONING_ROSTERS = tuple(_domain_rosters(
    "base_skill_mini_reasoning_pins.json", "6a4de575b5e98251805c84fbf7eefdc1091311f212c78861891537c3eb644d23",
    "384801da821c2bc96b335030f738e7766508cbcf"))
MINI_REPAIR_ROSTERS = tuple(_domain_rosters(
    "base_skill_mini_repair_pins.json", "eb687fad95ce339be6a80ecad8cce8ff00cbadc49e2e42ef355824c9eec8e172",
    "9469b8d069989e213ce8974991a507cae4ddbe0a"))
FIELD_ROSTERS = tuple(_domain_rosters(
    "base_skill_field_pins.json", "67c6ba7e6059b73f89d194f8763fd202d79a76a65a1c1b0a2c9bba2f77dfd43d",
    "63e1081f1ef3a1081310e44ef149c959d7f8a62b", counts=(96,)))
JOURNEY_ROSTERS = tuple(_domain_rosters(
    "base_skill_journey_pins.json", "0c9a47fe08e0d652cef6a587963e4fd93d5b9c93e846cbb1d10b5ed27342aa23",
    "63e1081f1ef3a1081310e44ef149c959d7f8a62b", counts=(42,)))
# P20 approvals pilot (W8b capacity, W8c revision approval): single decisions, no forks or replay.
APPROVAL_ROSTERS = tuple(_domain_rosters(
    "base_skill_approval_pins.json", "dd3a37fa90add68e5ac3a2708bffe8e97d3047521838a94e2aeff1289deedfe1",
    "029f27aee3832da9c3d83e4efb11e882106cafdf"))
INTELLECT_ROSTERS = tuple(_domain_rosters(
    "base_skill_intellect_pins.json", "8ba7391349e6bf060c817715eb63344484f8cec5262cdc7925d58c6eca5f8358",
    "23a0d71f0c4a70909e9f1096a3dff54cbb32eeb9"))
# A separate 18-slot INTELLECT-4 cohort; its first pair is the only open window.
INTELLECT_I15_ROSTERS = tuple(_domain_rosters(
    "base_skill_intellect_i15_pins.json", "abbba0ea123e769bb0667434be30f6545a51012af1efd33482e9947b816e7278",
    "23a0d71f0c4a70909e9f1096a3dff54cbb32eeb9", counts=(18,)))
# One Muse Glimmer 1.5 cohort, the same ten workflow requests at the same output allowance.
GLIMMER_ROSTERS = tuple(_domain_rosters(
    "base_skill_glimmer_pins.json", "38e8999ed0cf39ecdd632d13cbb2250ed2fa8337beb06cd3b8e59dff2759a32b",
    "552b72640014e1106f6c563c2c34b93495130264"))
# The rest of that cohort, one block per task: 22 slots, or 20 where M00327 already sent two.
GLIMMER_TASK_ROSTERS = tuple(_domain_rosters(
    "base_skill_glimmer_task_pins.json", "38dbd9c0e4e275f2e218f0ded68fd15bd6c2791c353ce4340f28c4f8590942cf",
    "552b72640014e1106f6c563c2c34b93495130264", counts=(20, 22)))
# Four separately gated Mistral 5 Flash workflow blocks from the Poet card source.
FLASH5_ROSTERS = tuple(_domain_rosters(
    "base_skill_flash5_pins.json", "5a6c4a680a386fbab568183e462cf0b50f61c6c88697422a0872b803503813cf",
    "9f3206401fc7b8b9fbc7b36252556dc762637755", counts=(10, 18, 20)))
# Four matched Mistral 5 Nano workflow blocks from Poet-26B commit 1ee7538961490bf08816e7a1163c06af3865519d.
NANO5_ROSTERS = tuple(_domain_rosters(
    "base_skill_nano5_pins.json", "aad55b7c317252744f3ea1873976ab19ffc5011f1321e8eaa3da782f0690861a",
    "1ee7538961490bf08816e7a1163c06af3865519d", counts=(10, 18, 20)))
# Only the four immutable matched blocks in Poet #205 may use Astra.
ASTRA_ROSTERS = tuple(_domain_rosters(
    "base_skill_astra_pins.json", "dc5ea0da552125aff4e8625ca88207276d8ccdc049d6f8c91839fb5d80e0089d",
    "0c811aa95e6a515f3fbe0f718ee97390d91d47b8", counts=(10, 18, 20)))
SALES_WRITING_ROSTERS = tuple(_domain_rosters(
    "base_skill_sales_writing_pins.json", "93eaa8dfdd0e4aa473e48fe2e5c383b8ffb7e7c5bb44207f5768e9dcb9e192ce",
    "1eadf554e95347570273d3fcf784711595f87dcb", counts=(12, 262)))
SALES_SCREEN_ROSTERS = tuple(_domain_rosters(
    "base_skill_sales_screen_pins.json", "cc091b2ab9704b60ce298993d72f5dff34a69b6c5d7b4cc3f7f439e2def7c327",
    "905b955353cc7dfaf706258e200126efb7c955d2", counts=(12,)))
SALES_BASETEN_ROSTERS = tuple(_domain_rosters(
    "base_skill_sales_baseten_pins.json", "a183129ca8ef2c09bb1e6ee10ed6c57cbf313a31b080de687584f4754501229e",
    "48af219485591314b73581dd3e6efaf808926990", counts=(12,)))
SALES_PANEL_ROSTERS = tuple(_domain_rosters(
    "base_skill_sales_panel_pins.json", "4428ea4d7bd777ef771830ea51e94657a6c501f7bdb92c02b293f8418ad880bc",
    "7868c4997090adc97f3af3286b6695ca2535c7ce", counts=(12,)))
SALES_REVISED_ROSTERS = tuple(_domain_rosters(
    "base_skill_sales_revised_pins.json", "417bad6e49da79379a20c2534da23f0ed22ac7755bf559c3dcb05dc8bfff5fb6",
    "e7a893c0e5ce622bd4f76275cebd1a824e978514", counts=(12,)))
SALES_COUNTED_ROSTERS = tuple(_domain_rosters(
    "base_skill_sales_counted_pins.json", "4b5539000bb0eac4aa3256ed2307d6aa10214b88916be8ce823d844b7e8f2075",
    "fc09210b4e272d2abd153654fb252b2da3b42a24", counts=(12,)))
SALES_COMPLETE_ROSTERS = tuple(_domain_rosters(
    "base_skill_sales_complete_pins.json", "bef83fac9c7d506ab4d2275bca44a904bf1abe3d779928131493738c2fb0538b",
    "91aa29f62a39d5b84e34a03ba26ee040813cfa4a", counts=(12,)))
SALES_PRIMARY_ROSTERS = tuple(_domain_rosters(
    "base_skill_sales_primary_pins.json", "76f5efb9c69f151605e49c04fd7059219497c0b44bfe6e23a079f0b45c42acc9",
    "bb73fd912f91e8b53fff419371763dc2fb8e672d", counts=(262,)))
ROSTERS = (LEGACY_ROSTERS + DOMAIN_ROSTERS + DECISION_ROSTERS + MOPD_ROSTERS
           + BOUNDARY_ROSTERS + CHALLENGE_ROSTERS + FRAGMENT_ROSTERS + CONTRAST_ROSTERS
           + WORKFLOW_ROSTERS + REPAIR_ROSTERS + BUDGET_ROSTERS + RESERVATION_ROSTERS
           + MINI_OUTPUT_ROSTERS + MINI_REASONING_ROSTERS + MINI_REPAIR_ROSTERS
           + FIELD_ROSTERS + JOURNEY_ROSTERS + APPROVAL_ROSTERS + INTELLECT_ROSTERS
           + GLIMMER_ROSTERS + GLIMMER_TASK_ROSTERS + FLASH5_ROSTERS + INTELLECT_I15_ROSTERS + NANO5_ROSTERS
           + ASTRA_ROSTERS + SALES_WRITING_ROSTERS + SALES_SCREEN_ROSTERS + SALES_BASETEN_ROSTERS
           + SALES_PANEL_ROSTERS + SALES_REVISED_ROSTERS + SALES_COUNTED_ROSTERS + SALES_COMPLETE_ROSTERS + SALES_PRIMARY_ROSTERS)


# One aggregate commitment. Never publish per-request identifiers. The serving
# archive, collector and watch reader must each recognize the same private file.
FACILITY_PIN = "d8c7997eb9a1d8af6610e10d2a6e6f304c1c51d1dd4b99658adeb10e70908fc2"
FACILITY_FILE = Path.home() / ".local/share/leadpoet/collection/pilot/paid/experiment-inputs/facility-roster.json"


def _private_roster(path, pin, limit):
    """Read only the pinned private file. Missing files cannot enable a roster."""
    import os
    import stat

    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(fd, "rb") as stream:
            info = os.fstat(stream.fileno())
            if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
                return None
            raw = stream.read(limit + 1)
    except OSError:
        return None
    if len(raw) > limit or sha256(raw).hexdigest() != pin:
        return None
    return json.loads(raw, object_pairs_hook=_unique)


def facility_rosters(path, existing):
    pin = _private_roster(path, FACILITY_PIN, 4096)
    if pin is None:
        return ()
    roster = Roster(pin["ID"], pin["prefix"], pin["block"], pin["schemas"][0], tuple(pin["hashes"]),
                    SOURCE="502aa1c6b476134180a5a5c97ecf6bdbf0ed6293", MODEL=pin["model"],
                    MAX_TOKENS=pin["tokens"], CAP_MICROUSD=pin["cap"], lane=pin["lane"], arm=pin["arm"])
    wires = set(roster.hashes)
    if len(wires) != roster.COUNT or any(
        r.ID == roster.ID or r.prefix == roster.prefix or r.BLOCK_SHA == roster.BLOCK_SHA
        or not wires.isdisjoint(r.hashes) for r in existing
    ):
        return ()
    return (roster,)


FACILITY_ROSTERS = facility_rosters(FACILITY_FILE, ROSTERS)
ROSTERS += FACILITY_ROSTERS

# Card 424. Only the set commitment is public. Scope release remains in the
# native queue. The first two ten-slot blocks are the entire unscored audit.
DISCLOSURE_PIN = "b901223932623fdb4b16db26191fdd600b59c118490f236f175f76cba7970f59"
DISCLOSURE_FILE = FACILITY_FILE.with_name("quote-rosters.json")


def _mini_rosters(pins, existing, expected, source, arm, tokens):
    """Reject the entire private pack on any mismatch, including prior wires."""
    if not isinstance(pins, list) or len(pins) != len(expected):
        return ()
    wire_set = {wire for roster in existing for wire in roster.hashes}
    blocks = {r.BLOCK_SHA for r in existing}
    prefixes = {r.prefix for r in existing}
    names = {r.ID for r in existing}
    result = []
    for pin, (prefix, name, lane, cap) in zip(pins, expected):
        hashes, schemas = tuple(pin["hashes"]), tuple(pin["schemas"])
        if (pin["ID"] != name or pin["prefix"] != prefix or name in names or prefix in prefixes
                or pin["model"] != ranked.MINI or pin["cap"] != cap or pin["tokens"] != tokens
                or pin["lane"] != lane or pin["arm"] != arm or pin["block"] in blocks
                or len(schemas) != 10 or len(hashes) != 10 or len(set(hashes)) != 10
                or not wire_set.isdisjoint(hashes)):
            return ()
        blocks.add(pin["block"])
        wire_set.update(hashes)
        result.append(Roster(name, prefix, pin["block"], schemas[0], hashes,
                             SOURCE=source, MODEL=ranked.MINI,
                             MAX_TOKENS=tokens, CAP_MICROUSD=cap, lane=lane, arm=arm,
                             slot_schemas=schemas))
    return tuple(result)


def disclosure_rosters(path, existing):
    pins = _private_roster(path, DISCLOSURE_PIN, 96 * 1024)
    expected = [(f"QD{i:02d}", f"base-skills-contrast-qd{i:02d}-d424", "contrast", 5000)
                for i in range(48)]
    return _mini_rosters(pins, existing, expected, "d6285a568f281c8d193ccdf5823ac963b0c876d2", "D424", 8192)


DISCLOSURE_ROSTERS = disclosure_rosters(DISCLOSURE_FILE, ROSTERS)
ROSTERS += DISCLOSURE_ROSTERS


# Card 115. Provider ceilings are the maximum bound of the ten wires in each block.
# Only AW00 and AR00 can open initially. An input file cannot release a scope.
ADDITION_PIN = "aa752203f784cf9df89203f8c81decd0baeef14146669937c03bb3efae16b7c4"
ADDITION_FILE = FACILITY_FILE.with_name("additions-rosters.json")


def addition_rosters(path, existing):
    pins = _private_roster(path, ADDITION_PIN, 24 * 1024)
    expected = []
    for tag, lane, caps in (
        ("AW", "additions_fit", (5248, 5244, 5244, 5245, 5243, 5249)),
        ("AR", "additions_handoff", (5134, 5138, 5138, 5145, 5138, 5146)),
    ):
        for i, cap in enumerate(caps):
            prefix = f"{tag}{i:02d}"
            expected.append((prefix, f"base-skills-additions-{prefix.lower()}-a134", lane, cap))
    return _mini_rosters(pins, existing, expected, "eb914a2f27f5547c4c6d6f91eec634d0dbd14cf0", "A134", 32768)


ADDITION_ROSTERS = addition_rosters(ADDITION_FILE, ROSTERS)
ROSTERS += ADDITION_ROSTERS


# Commercial state repair. Only a reviewed, complete private set is recognized.
# Admission, funding and later releases are separate native queue decisions.
STATE_PIN = "2367e966c0cb6f00c358b98dd784ace2f543d6919314cf35b4610f84ce25f400"
STATE_FILE = FACILITY_FILE.with_name("state-rosters.json")
_STATE_TERMS = (
    ("G", ranked.MUSE_GLIMMER, 23000), ("F", ranked.MISTRAL_5_FLASH, 6000),
    ("N", ranked.MISTRAL_5_NANO, 3000), ("D", ranked.DEEPSEEK_V41_FLASH_1214, 23000),
    ("M", ranked.MINI, 3000),
)


def state_rosters(path, existing):
    return _ledger_rosters(path, existing, STATE_PIN, "SR", "baa1dbc855e09094a0cfa7d84f896c3c72183b00")


LINKED_PIN = "588ee4384d9bde5e44c854f21f684274b920c6759b41dfa8be3914aad75663f5"
LINKED_FILE = FACILITY_FILE.with_name("linked-rosters.json")


def linked_rosters(path, existing):
    # Check wire overlap against the full prior panel, including unissued views.
    if len(STATE_ROSTERS) != 65 or not all(any(x is r for x in existing) for r in STATE_ROSTERS):
        return ()
    return _ledger_rosters(path, existing, LINKED_PIN, "LR", "2e32ac05d341f332599e5a56b9cfbc2c88993bd1")


def _ledger_rosters(path, existing, digest, namespace, source):
    pins = _private_roster(path, digest, 192 * 1024)
    if not isinstance(pins, list) or len(pins) != 65:
        return ()
    seen = {h for r in existing for h in r.hashes}
    blocks = {r.BLOCK_SHA for r in existing}
    names = {r.ID for r in existing}
    prefixes = {r.prefix for r in existing}
    result = []
    for i, pin in enumerate(pins):
        wave, arm = divmod(i, len(_STATE_TERMS))
        code, model, cap = _STATE_TERMS[arm]
        prefix = f"{namespace}{code}{wave:02d}"
        name = f"base-skills-repair-{prefix.lower()}-state"
        hashes, schemas = tuple(pin["hashes"]), tuple(pin["schemas"])
        if (pin["ID"] != name or name in names or pin["prefix"] != prefix or prefix in prefixes
                or pin["model"] != model or pin["cap"] != cap or pin["tokens"] != 16384
                or pin["arm"] != "STATE" or pin["lane"] != "state_repair" or pin["block"] in blocks
                or len(hashes) != 20 or len(schemas) != 20 or len(set(hashes)) != 20 or not seen.isdisjoint(hashes)):
            return ()
        seen.update(hashes)
        blocks.add(pin["block"])
        result.append(Roster(name, prefix, pin["block"], schemas[0], hashes,
                             SOURCE=source, MODEL=model, COUNT=20,
                             MAX_TOKENS=16384, CAP_MICROUSD=cap, lane="state_repair", arm="STATE",
                             slot_schemas=schemas))
    return tuple(result)


STATE_ROSTERS = state_rosters(STATE_FILE, ROSTERS)
ROSTERS += STATE_ROSTERS
LINKED_ROSTERS = linked_rosters(LINKED_FILE, ROSTERS)
ROSTERS += LINKED_ROSTERS

ESCALATION_PIN = "4417edc1c6273065370d49a468103e4161901d4d12f2b57439db0dcb4c096ea3"
ESCALATION_FILE = FACILITY_FILE.with_name("escalation-rosters.json")


def escalation_rosters(path, existing):
    """Admit the frozen paired study only after checking every preceding wire."""
    if len(STATE_ROSTERS) != 65 or len(LINKED_ROSTERS) != 65:
        return ()
    installed = {id(r) for r in existing}
    if any(id(r) not in installed for r in STATE_ROSTERS + LINKED_ROSTERS):
        return ()
    sequence = [(mode, term) for term in _STATE_TERMS for mode in ("Q", "D")]
    return _decision_rosters(path, existing, ESCALATION_PIN, sequence, "E", "escalation",
                             "90db17378970051aa74c0349e1028d08f6c65e14")


def _decision_rosters(path, existing, checksum, sequence, group, study, source):
    pins = _private_roster(path, checksum, 384 * 1024)
    if not isinstance(pins, list) or len(pins) != 13 * len(sequence):
        return ()
    seen = {h for r in existing for h in r.hashes}
    blocks = {r.BLOCK_SHA for r in existing}
    names = {r.ID for r in existing}
    prefixes = {r.prefix for r in existing}
    result = []
    for i, pin in enumerate(pins):
        wave, n = divmod(i, len(sequence))
        mode, (code, model, cap) = sequence[n]
        arm = "E" + mode
        prefix = f"{group}{mode}{code}{wave:02d}"
        name = f"base-skills-{study}-" + prefix.lower()
        hashes, schemas = tuple(pin["hashes"]), tuple(pin["schemas"])
        if (pin["ID"] != name or name in names or pin["prefix"] != prefix or prefix in prefixes
                or pin["model"] != model or pin["cap"] != cap or pin["tokens"] != 16384
                or pin["arm"] != arm or pin["lane"] != "escalation" or pin["block"] in blocks
                or len(hashes) != 20 or len(schemas) != 20 or len(set(schemas)) != 1
                or len(set(hashes)) != 20 or not seen.isdisjoint(hashes)
                or (result and result[0].schema_hash != schemas[0])):
            return ()
        seen.update(hashes)
        blocks.add(pin["block"])
        result.append(Roster(name, prefix, pin["block"], schemas[0], hashes,
                             SOURCE=source, MODEL=model, COUNT=20,
                             MAX_TOKENS=16384, CAP_MICROUSD=cap, lane="escalation", arm=arm,
                             slot_schemas=schemas))
    return tuple(result)


ESCALATION_ROSTERS = escalation_rosters(ESCALATION_FILE, ROSTERS)
ROSTERS += ESCALATION_ROSTERS


CONFLICT_PIN = "d6c0607568bcb910c331b507fd4d1101b6f6d576a837915872e232c66c588d67"
CONFLICT_FILE = FACILITY_FILE.with_name("conflict-rosters.json")


def conflict_rosters(path, existing):
    """Use the same signed arms, with only validated quick endpoints on new work."""
    installed = {id(r) for r in existing}
    if len(ESCALATION_ROSTERS) != 130 or any(id(r) not in installed for r in ESCALATION_ROSTERS):
        return ()
    # Glimmer and both Mistrals rejected reasoning disablement in the earlier opening.
    sequence = [("D", term) for term in _STATE_TERMS]
    sequence.extend(("Q", term) for term in _STATE_TERMS
                    if term[1] in (ranked.DEEPSEEK_V41_FLASH_1214, ranked.MINI))
    return _decision_rosters(path, existing, CONFLICT_PIN, sequence, "C", "conflict",
                             "e25721111fd045e45e49e15e7c8978803ff5d4cf")


CONFLICT_ROSTERS = conflict_rosters(CONFLICT_FILE, ROSTERS)
ROSTERS += CONFLICT_ROSTERS

AUTHORITY_PIN = "aaed0fd68f3e7e63a721b737102943c73b11ad0b1c6b8a39d65a6f79d053990c"
AUTHORITY_FILE = FACILITY_FILE.with_name("authority-rosters.json")


def authority_rosters(path, existing):
    """Only new paired records, in default reasoning mode on three approved routes."""
    installed = {id(r) for r in existing}
    if len(CONFLICT_ROSTERS) != 91 or any(id(r) not in installed for r in CONFLICT_ROSTERS):
        return ()
    sequence = [("D", term) for term in _STATE_TERMS if term[0] in ("G", "N", "D")]
    return _decision_rosters(path, existing, AUTHORITY_PIN, sequence, "Z", "authority",
                             "139c75b78ed622fdca4579c308819c18c6c3e694")


AUTHORITY_ROSTERS = authority_rosters(AUTHORITY_FILE, ROSTERS)
ROSTERS += AUTHORITY_ROSTERS

# Poet mini-factory-wording-2026-12-23. Recognition only, no scope or queue grant.
WORDING_PIN = "62b629500ce5e41f46cb60088e59974e5a41860055b3ba79319499697c4705b1"
WORDING_FILE = FACILITY_FILE.with_name("wording-rosters.json")


def _fragment_rosters(path, existing, pin, first):
    """Load only the four frozen private blocks under the original fragment contract."""
    pins = _private_roster(path, pin, 16 * 1024)
    base = FRAGMENT_ROSTERS[0]
    if not isinstance(pins, list) or len(pins) != 4 or any(
            not isinstance(p, dict) or p.get("schemas") != [base.schema_hash] for p in pins):
        return ()
    # The fragment planner writes one shared schema. The Mini validator expects one per slot.
    expanded = [dict(p, schemas=p["schemas"] * base.COUNT) for p in pins]
    expected = [(f"MF{i}", f"base-skills-mini-fragment-{i}-a135", "fragment", 1000)
                for i in range(first, first+4)]
    return _mini_rosters(expanded, existing, expected, base.SOURCE, "A135", 4096)


def wording_rosters(path, existing):
    return _fragment_rosters(path, existing, WORDING_PIN, 9)


WORDING_ROSTERS = wording_rosters(WORDING_FILE, ROSTERS)
ROSTERS += WORDING_ROSTERS

PROMISE_PIN = "77e4e1710a4728bab239cdc3b80744c0cb5f2a9e103ec39c04d44afb6eaa6eb3"
PROMISE_FILE = FACILITY_FILE.with_name("promise-rosters.json")


def promise_rosters(path, existing):
    """Admit only the frozen, disjoint certificate check on three reasoning routes."""
    installed = {id(r) for r in existing}
    if len(AUTHORITY_ROSTERS) != 39 or any(id(r) not in installed for r in AUTHORITY_ROSTERS):
        return ()
    sequence = [("D", term) for term in _STATE_TERMS if term[0] in ("G", "N", "D")]
    return _decision_rosters(path, existing, PROMISE_PIN, sequence, "Y", "promise",
                             "40e8681e53076046729e815cd0b0e1e9cb15c68c")


PROMISE_ROSTERS = promise_rosters(PROMISE_FILE, ROSTERS)
ROSTERS += PROMISE_ROSTERS

# Poet 670. Recognize the four new source contrasts only with their own private pin.
ADVOCACY_PIN = "3808dd63189cd3b060f52f432597456f7df7e5baa8b2fcb401580feb25e7aa88"
ADVOCACY_FILE = FACILITY_FILE.with_name("advocacy-rosters.json")


def advocacy_rosters(path, existing):
    return _fragment_rosters(path, existing, ADVOCACY_PIN, 13)


ADVOCACY_ROSTERS = advocacy_rosters(ADVOCACY_FILE, ROSTERS)
ROSTERS += ADVOCACY_ROSTERS


# Poet 750. Recognition of frozen request digests never selects or funds a slot.
EMAIL_REVISION_FILE = FACILITY_FILE.with_name("email-revision-rosters.json")
EMAIL_REVISION_PIN = "a43e178c362ed0c01fc5e6e8785eaa500dabe2e8fbf1dd2261312f0b0b5595a9"
EMAIL_REVISION_SOURCE = "d39c846b0ea5990a99cfcdff19d70cdf13f271a3"
EMAIL_REVISION_SCHEMA = "565ec19c0d2a7ec36ed20f1adc3c619024b1360c5078902a3af85de6c029a36d"


def email_revision_rosters(path, existing):
    pins = _private_roster(path, EMAIL_REVISION_PIN, 65536)
    if not isinstance(pins, list) or len(pins) != 20:
        return ()
    seen = {h for r in existing for h in r.hashes}
    blocks = {r.BLOCK_SHA for r in existing}
    names = {r.ID for r in existing}
    prefixes = {r.prefix for r in existing}
    result = []
    for index, pin in enumerate(pins):
        wave, arm = divmod(index, 2)
        tag, model, cap = (("G", ranked.MUSE_GLIMMER, 13250), ("M", ranked.MINI, 1750))[arm]
        prefix = f"E{tag}{wave:02d}"
        name = "base-skills-mail-" + prefix.lower()
        hashes = tuple(pin["hashes"])
        if (pin["ID"] != name or pin["prefix"] != prefix or name in names or prefix in prefixes
                or pin["block"] in blocks or pin["model"] != model or pin["cap"] != cap
                or pin["tokens"] != 8192 or pin["arm"] != "ED" or pin["lane"] != "email_revision"
                or pin["schemas"] != [EMAIL_REVISION_SCHEMA] * 20 or len(hashes) != 20
                or len(set(hashes)) != 20 or not seen.isdisjoint(hashes)):
            return ()
        seen.update(hashes)
        blocks.add(pin["block"])
        result.append(Roster(name, prefix, pin["block"], EMAIL_REVISION_SCHEMA, hashes,
                             SOURCE=EMAIL_REVISION_SOURCE, MODEL=model, COUNT=20,
                             MAX_TOKENS=8192, CAP_MICROUSD=cap, lane="email_revision", arm="ED"))
    return tuple(result)


EMAIL_REVISION_ROSTERS = email_revision_rosters(EMAIL_REVISION_FILE, ROSTERS)
ROSTERS += EMAIL_REVISION_ROSTERS


# Card 135. One independent first-step audit only. A134 means default reasoning.
# The reachable and unavailable scored views and every follow-up remain outside this roster.
WITHHELD_PILOT = {
    "ID": "base-skills-withheld-wf135-a134", "prefix": "WF135", "arm": "A134",
    "lane": "withheld", "tokens": 32768, "cap": 5200, "model": ranked.MINI,
    "block": "0d4879bf13246fa3360fcf1d9c220d92eaf5f2c59340cf91c5c07d240918e453",
    "hashes": [
        "e2779c95de70879f726e03d3e905999d198484dde4d2b754f0232e41a1b261db",
        "e628a07550ff1f790173eeae6aaab99311c07fd94ffe8f7b4cd5d4b697c3f03c",
        "ffcd7ffb7673927c2d3533b6d7c1738ac414fcc3243a3304610d32b3bff0aea3",
        "581fc7215cee523adb02308c021d824cb4f835ef751c6b628ddd5601163235e2",
        "c0598c68c0cd8ef3ded5a1275cff0eb467eccb269b21342cf41f7e81e7360c40",
        "c636f61bd380583b5f44a79f921e554a968b9c2d05658393ebefd4a64ad97480",
        "20e519cc3d648f673595e4e4e09bffc695de973cbba90707ad3592a3b96976f7",
        "6791cb667b979fbd1f642ead7bdf24f7abdfe0a7fa0b3f9466146cb4bb56a74e",
        "42f0d6408bc53283e308358beaced72948f2b331d5df3d377c175c5fcef0e429",
        "3db55cb6e6ec1ac758ae8b1d5bc125e108ef1a09bf662e7f63d7510c4a596e31",
    ],
    "schemas": [
        "2b567633a8ae2d753db77f10de0b8fa9dd66283b94f3e7b779e8b0a2bfd5b808",
        "daf9abac2e44251034c0add1714f00a2b3908a7229b024c4a0a631bc66f1ccce",
        "0f8c4a1d473ecb7c4afbf0ef188be58ca32a5d07e8c5e75897993e647cec3899",
        "2b567633a8ae2d753db77f10de0b8fa9dd66283b94f3e7b779e8b0a2bfd5b808",
        "daf9abac2e44251034c0add1714f00a2b3908a7229b024c4a0a631bc66f1ccce",
        "0f8c4a1d473ecb7c4afbf0ef188be58ca32a5d07e8c5e75897993e647cec3899",
        "2b567633a8ae2d753db77f10de0b8fa9dd66283b94f3e7b779e8b0a2bfd5b808",
        "daf9abac2e44251034c0add1714f00a2b3908a7229b024c4a0a631bc66f1ccce",
        "0f8c4a1d473ecb7c4afbf0ef188be58ca32a5d07e8c5e75897993e647cec3899",
        "2b567633a8ae2d753db77f10de0b8fa9dd66283b94f3e7b779e8b0a2bfd5b808",
    ],
}
WITHHELD_ROSTERS = _mini_rosters(
    [WITHHELD_PILOT], ROSTERS, [("WF135", "base-skills-withheld-wf135-a134", "withheld", 5200)],
    "b6b76836ad8fc3e73d6c3f1c17fa278b80c79c18", "A134", 32768,
)
ROSTERS += WITHHELD_ROSTERS

# Poet 754. Five waves of four Mini arms and one Glimmer control. Selection is separate.
PARTNER_BINDING_FILE = FACILITY_FILE.with_name("partner-binding-rosters.json")
PARTNER_BINDING_PIN = "ce13ff0a936bc408eb19d78cd4b4bfe751ff38472f4a982d37392e03f6a02917"
PARTNER_BINDING_SOURCE = "f3ad60ffe6488da42748ca80fc784cd3cb4cffd0"
PARTNER_BINDING_SCHEMA = "f9b56e7ef3328cf28204a91a7fb2fa24a33d38d9e58ad336db9b1d60e0a40a20"


def _paired_rosters(pins, existing, *, waves, arms, stem, study, lane, tokens, schema, source):
    if not isinstance(pins, list) or len(pins) != waves * len(arms):
        return ()
    seen = {h for r in existing for h in r.hashes}
    blocks = {r.BLOCK_SHA for r in existing}
    names = {r.ID for r in existing}
    prefixes = {r.prefix for r in existing}
    result = []
    for i, pin in enumerate(pins):
        wave, arm = divmod(i, len(arms))
        label, model, cap = arms[arm]
        prefix = f"{stem}{label}{wave:02d}"
        name = f"base-skills-{study}-{prefix.lower()}"
        hashes = tuple(pin["hashes"])
        if (pin["ID"] != name or pin["prefix"] != prefix or name in names or prefix in prefixes
                or pin["block"] in blocks or pin["model"] != model or pin["cap"] != cap
                or pin["tokens"] != tokens or pin["arm"] != "ED" or pin["lane"] != lane
                or pin["schemas"] != [schema] * 20 or len(hashes) != 20
                or len(set(hashes)) != 20 or not seen.isdisjoint(hashes)):
            return ()
        seen.update(hashes)
        blocks.add(pin["block"])
        result.append(Roster(name, prefix, pin["block"], schema, hashes,
                             SOURCE=source, MODEL=model, COUNT=20,
                             MAX_TOKENS=tokens, CAP_MICROUSD=cap, lane=lane, arm="ED"))
    return tuple(result)


def partner_binding_rosters(path, existing):
    return _paired_rosters(
        _private_roster(path, PARTNER_BINDING_PIN, 81920), existing,
        waves=5, arms=tuple((label, ranked.MINI, 1750) for label in "ABCD") + (("G", ranked.MUSE_GLIMMER, 13250),),
        stem="Z", study="partner", lane="partner_binding", tokens=8192,
        schema=PARTNER_BINDING_SCHEMA, source=PARTNER_BINDING_SOURCE,
    )


PARTNER_BINDING_ROSTERS = partner_binding_rosters(PARTNER_BINDING_FILE, ROSTERS)
ROSTERS += PARTNER_BINDING_ROSTERS

# Poet 756. Precedence pairs are separate from the stopped partner-binding requests.
PRECEDENCE_PAIR_FILE = FACILITY_FILE.with_name("precedence-pair-rosters.json")
PRECEDENCE_PAIR_PIN = "2a620c2fe82b573dba521589dcc3dfd9c4d7d972ea0bfce861206cc8ecc7d3c9"
PRECEDENCE_PAIR_SOURCE = "52e296ecb331fcdc5e8918bb8eed6ebf5257ea55"
PRECEDENCE_PAIR_SCHEMA = "700cfe8ac3f2e2dd001cb9f8a71705710827e4da034d0d1a8dd1be44bd64a6a0"


def precedence_pair_rosters(path, existing):
    return _paired_rosters(
        _private_roster(path, PRECEDENCE_PAIR_PIN, 65536), existing,
        waves=6, arms=(("M", ranked.MINI, 3000), ("G", ranked.MUSE_GLIMMER, 22500),
                       ("N", ranked.MISTRAL_5_NANO, 3100)),
        stem="VP", study="rule", lane="precedence_pair", tokens=16384,
        schema=PRECEDENCE_PAIR_SCHEMA, source=PRECEDENCE_PAIR_SOURCE,
    )


PRECEDENCE_PAIR_ROSTERS = precedence_pair_rosters(PRECEDENCE_PAIR_FILE, ROSTERS)
ROSTERS += PRECEDENCE_PAIR_ROSTERS

# Poet 757. Two default routes per wave, each with its own private wires.
AUDIENCE_SCOPE_FILE = FACILITY_FILE.with_name("audience-scope-rosters.json")
AUDIENCE_SCOPE_PIN = "fc1905e5895dfa7254d4beb1d840a387ea3dca3bac4dd5f60608a1f76ee0804f"
AUDIENCE_SCOPE_SOURCE = "2656fc9e458790ebd1b20d0c38585326c1fa2cb2"
AUDIENCE_SCOPE_SCHEMA = "fab3a7e6a5d9acd64c7f4833212337f0f9739792b75ad3f828d4dbd7619ad34b"


def audience_scope_rosters(path, existing):
    return _paired_rosters(
        _private_roster(path, AUDIENCE_SCOPE_PIN, 81920), existing,
        waves=12, arms=(("M", ranked.MINI, 3000), ("N", ranked.MISTRAL_5_NANO, 3100)),
        stem="AS", study="scope", lane="audience_scope", tokens=16384,
        schema=AUDIENCE_SCOPE_SCHEMA, source=AUDIENCE_SCOPE_SOURCE,
    )


AUDIENCE_SCOPE_ROSTERS = audience_scope_rosters(AUDIENCE_SCOPE_FILE, ROSTERS)
ROSTERS += AUDIENCE_SCOPE_ROSTERS

# Poet 700. Bind only the ten reviewed source requests.
SALES_POLICY_HASHES = (
    'e39fe8285a962ecb3fd8a028f2b88e40637ad6747374614ca683096fe744a4c4',
    'aeed2a7ab7ae0a8d6b1f300973b592caaf4d19d3b41c45d882c833c06564314b',
    'e6608fe1d09bf70dbe8f88b4df86b94b9385c779d3874cabbef0c9dc1605510e',
    '95a1d13ff1018fd55d2dcdbd75d49dd8cb2339f56f24d0a3c62b56ce090a3a9a',
    'd2a8b489ce8b37f76f3521a7d49e5353cf6dc20bd4c8213f4ee803b8d3a9f48c',
    '14be7388ca83b86856276f2eea68240b249d29aabd81148b26c0705989077fd7',
    '264f117648edd0f4d3edec52efdbeb630e66a48e2f4e720cb5326469092daf18',
    'fe5ce25239936930083d49045bf2dc34887a03469c0bed89530869c6f5c67739',
    'f88de617bd2b01769386238b5fd02fa14fe2458be24b6bd5f6344f865ad00699',
    'b2f194c3d34a5812950897ca16d2edf01c2fca9c49c29a63c3328636202c99fd',
)


def sales_policy_rosters(existing):
    r = Roster('base-skills-mini-sales-policy-1-a135', 'MSP1', '303a5e9a596df6d93029f27ff88b30a8ffc0b8b7b89b4e323d23225b823c52fa',
               '6604cad43127a238cf2480a21f3757cfbf512389f5a151e6964b54418056f1fa', SALES_POLICY_HASHES,
               SOURCE='aa9cfc026c73267af735ea86614011dc6a91b927', MODEL=ranked.MINI, MAX_TOKENS=4096,
               CAP_MICROUSD=5000, lane='sales-policy', arm='A135')
    if (len(set(r.hashes)) != r.COUNT or any(
            other.ID == r.ID or other.prefix == r.prefix or other.BLOCK_SHA == r.BLOCK_SHA
            or not set(other.hashes).isdisjoint(r.hashes) for other in existing)):
        return ()
    return (r,)


SALES_POLICY_ROSTERS = sales_policy_rosters(ROSTERS)
ROSTERS += SALES_POLICY_ROSTERS


# Poet 746. Keep the failed MSP1 attempt separate from the new source check.
SALES_SOURCE_HASHES = (
    "bb046d362404297e3fd452bf09613aea086228284fde578c89cb67d53bf153d3",
    "686b16959393c74e11cf5c2f97f3aa54bee49d18bac30e77a4ce9efca023610f",
    "84d0b1eba5c5e76f92782ad9b4853ae614d40613f67fecb5b21df634a77a404a",
    "321c6cf33a41271707de716bd018095b212bf348b76f7a33e9fa2165a096f6df",
    "619c24423f12c1833186133fdb5ad5ea9708075799f3fcdf93d8077e8584f3dc",
    "0526398d67a1f49c570404e15b64f1e85e62ad49e0a660787366081f2a3c6277",
    "59cd2a5d2222fe75903560e59d84dc676ae8b56184e04ab2c5bf37788acfd81e",
    "8967e61f08757307f36a3e4a87bc834c15cfaf37fe7fd18be20e2470f1ae3658",
    "db613635e379d88748b587927dded03175c11bb6156ac4a732996956fbedf674",
    "65c6e377a17393424bcf2ad844de4c3b2a36639f0257bde0dc19ffdcbea2508c",
)


def sales_source_rosters(existing):
    from dataclasses import replace

    if len(SALES_POLICY_ROSTERS) != 1 or SALES_POLICY_ROSTERS[0] not in existing:
        return ()
    roster = replace(SALES_POLICY_ROSTERS[0], ID="base-skills-mini-sales-policy-2-a135", prefix="MSP2",
                     SOURCE="b6b76836ad8fc3e73d6c3f1c17fa278b80c79c18",
                     BLOCK_SHA="dd3eed71b282197ee2609f0e57234b735f162ea4ee939aa359d3335164ef3247",
                     hashes=SALES_SOURCE_HASHES)
    if len(roster.hashes) != roster.COUNT or len(set(roster.hashes)) != roster.COUNT:
        return ()
    if any(r.ID == roster.ID or r.prefix == roster.prefix or r.BLOCK_SHA == roster.BLOCK_SHA
           or not set(r.hashes).isdisjoint(roster.hashes) for r in existing):
        return ()
    return (roster,)


SALES_SOURCE_ROSTERS = sales_source_rosters(ROSTERS)
ROSTERS += SALES_SOURCE_ROSTERS


def muse_study_rosters(path, existing, *, stem, source, pin, count):
    """Check a single privately pinned study. Admission still needs a reviewed registration."""
    def valid_hash(value):
        return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value)

    if (stem not in ("WF", "EO", "IS", "IV", "SP", "TC", "PC", "CL", "EC", "QS", "RG", "BN")
            or type(count) is not int or not 2 <= count <= 20000
            or not isinstance(source, str) or not re.fullmatch("[0-9a-f]{40}", source)
            or not valid_hash(pin) or ranked.SCORECARD_ROUTES[ranked.MUSE_GLIMMER] != "deepinfra/fp4"
            or ranked.REVISIONS[ranked.MUSE_GLIMMER] != "meta/muse-glimmer-1.5-20261218"):
        return ()
    pins = _private_roster(path, pin, 4 << 20)
    if not isinstance(pins, list) or not 1 <= len(pins) <= 1000:
        return ()
    names = {r.ID for r in existing}
    prefixes = {r.prefix for r in existing}
    blocks = {r.BLOCK_SHA for r in existing}
    seen = {h for r in existing for h in r.hashes}
    rosters = []
    for wave, row in enumerate(pins):
        prefix = f"{stem}{wave:03d}"
        name = "base-skills-muse-" + prefix.lower()
        if (not isinstance(row, dict) or set(row) != {
                "ID", "prefix", "block", "hashes", "schemas", "model", "tokens", "cap", "lane", "arm"}
                or row["ID"] != name or row["prefix"] != prefix or name in names or prefix in prefixes
                or not valid_hash(row["block"]) or row["block"] in blocks
                or row["model"] != ranked.MUSE_GLIMMER or row["lane"] != "muse_study" or row["arm"] != "ED"
                or type(row["cap"]) is not int or row["cap"] != 22500
                or type(row["tokens"]) is not int or row["tokens"] != 16384
                or not isinstance(row["hashes"], list) or not isinstance(row["schemas"], list)):
            return ()
        hashes, schemas = tuple(row["hashes"]), tuple(row["schemas"])
        if (not 2 <= len(hashes) <= 20 or len(schemas) != len(hashes)
                or not all(map(valid_hash, hashes + schemas))
                or len(set(hashes)) != len(hashes) or not seen.isdisjoint(hashes)):
            return ()
        seen.update(hashes)
        blocks.add(row["block"])
        rosters.append(Roster(name, prefix, row["block"], schemas[0], hashes, SOURCE=source,
                              MODEL=row["model"], COUNT=len(hashes), MAX_TOKENS=row["tokens"],
                              CAP_MICROUSD=row["cap"], lane=row["lane"], arm=row["arm"], slot_schemas=schemas))
    return tuple(rosters) if sum(r.COUNT for r in rosters) == count else ()


# Poet 882. A private roster match alone cannot activate any native window.
MUSE_IS_SOURCE = "a22f1b81bdc05f22ff058d84d10708c0b0225475"
MUSE_IS_PIN = "72b1491cda624144e751fe3eeeb0080d933e917445e11105ee7c6c9113fbac25"
MUSE_IS_FILE = FACILITY_FILE.with_name("muse-is-882-rosters.json")
MUSE_IS_ROSTERS = muse_study_rosters(
    MUSE_IS_FILE, ROSTERS, stem="IS", source=MUSE_IS_SOURCE, pin=MUSE_IS_PIN, count=2560)
ROSTERS += MUSE_IS_ROSTERS


# Poet 878. Scopes are approved separately from this roster.
MUSE_IV_SOURCE = "731a9d485c0f502b1b29486a75d3924be5fcf7db"
MUSE_IV_PIN = "54c5e5bc458a95f7afc6d56dff6becf6d91d401ec2a0ce76cc566756d386ec9a"
MUSE_IV_FILE = FACILITY_FILE.with_name("muse-iv-878-rosters.json")
MUSE_IV_ROSTERS = muse_study_rosters(
    MUSE_IV_FILE, ROSTERS, stem="IV", source=MUSE_IV_SOURCE, pin=MUSE_IV_PIN, count=1920)
ROSTERS += MUSE_IV_ROSTERS


# Poet 880. Scopes are approved separately from this roster.
MUSE_SP_SOURCE = "304a6bd07fac49464acc17e318ec6b319f9c41e0"
MUSE_SP_PIN = "02699e184b85572d047e2029a664d0b380359ac569bf385d712ffdeeb912e182"
MUSE_SP_FILE = FACILITY_FILE.with_name("muse-sp-880-rosters.json")
MUSE_SP_ROSTERS = muse_study_rosters(
    MUSE_SP_FILE, ROSTERS, stem="SP", source=MUSE_SP_SOURCE, pin=MUSE_SP_PIN, count=2560)
ROSTERS += MUSE_SP_ROSTERS


# Poet 876. Full inventory is pinned but dormant until the corresponding scope is authorized.
MUSE_EO_SOURCE = "5a2164134e5a2a064aa0f7285fa1505dfbf40ffb"
MUSE_EO_PIN = "b961bd90687547164201b5cb65b7b5a06b41136aaf48e691d82858ac2656f62e"
MUSE_EO_FILE = FACILITY_FILE.with_name("muse-eo-876-rosters.json")
MUSE_EO_ROSTERS = muse_study_rosters(
    MUSE_EO_FILE, ROSTERS, stem="EO", source=MUSE_EO_SOURCE, pin=MUSE_EO_PIN, count=1920)
ROSTERS += MUSE_EO_ROSTERS


# Poet 908. Private evidence carry assignments, disabled until separately admitted.
MUSE_PC_SOURCE = "628a360a286bfcc41da999041b4388948843d555"
MUSE_PC_PIN = "32204a88d1732a19a39eb659df981891c6519aebca278863c7a06492da64c0bd"
MUSE_PC_FILE = FACILITY_FILE.with_name("muse-pc-908-rosters.json")
MUSE_PC_ROSTERS = muse_study_rosters(
    MUSE_PC_FILE, ROSTERS, stem="PC", source=MUSE_PC_SOURCE, pin=MUSE_PC_PIN, count=2040)
ROSTERS += MUSE_PC_ROSTERS

MUSE_STUDIES = MUSE_IS_ROSTERS + MUSE_IV_ROSTERS + MUSE_SP_ROSTERS + MUSE_EO_ROSTERS + MUSE_PC_ROSTERS


# Poet 907. Recognition only. Activation requires a separate approved window.
MUSE_CL_SOURCE = "550c40c6083b0065059005cc69735e53f9ecd516"
MUSE_CL_PIN = "70b00f574ecf44339d1a33d5f8cb78091e7db7cb891f77665128dfd0fe8d544f"
MUSE_CL_FILE = FACILITY_FILE.with_name("muse-cl-907-rosters.json")
MUSE_CL_ROSTERS = muse_study_rosters(
    MUSE_CL_FILE, ROSTERS, stem="CL", source=MUSE_CL_SOURCE, pin=MUSE_CL_PIN, count=600)
ROSTERS += MUSE_CL_ROSTERS
MUSE_STUDIES += MUSE_CL_ROSTERS


# Poet 909. A reviewed roster identifies requests. It does not authorize a draw.
MUSE_TC_SOURCE = "935b87c91731c8b27e750722e0e0f2af83da9685"
MUSE_TC_PIN = "346837fe0c85a717825a4a69476f68af9bdde5cde258468aa8db5dfbad67b1ac"
MUSE_TC_FILE = FACILITY_FILE.with_name("muse-tc-909-rosters.json")
MUSE_TC_ROSTERS = muse_study_rosters(
    MUSE_TC_FILE, ROSTERS, stem="TC", source=MUSE_TC_SOURCE, pin=MUSE_TC_PIN, count=1320)
ROSTERS += MUSE_TC_ROSTERS
MUSE_STUDIES += MUSE_TC_ROSTERS


# Poet 919. No selection or permission to submit from registration alone.
MUSE_EC_SOURCE = "4c38e7e7fe06213bbd85167d0282113aebb3a1b9"
MUSE_EC_PIN = "ae97f4606285b7526894e23fb3f3dbeff35afa7e61e10d43d88553d0cce393bd"
MUSE_EC_FILE = FACILITY_FILE.with_name("muse-ec-919-rosters.json")
MUSE_EC_ROSTERS = muse_study_rosters(
    MUSE_EC_FILE, ROSTERS, stem="EC", source=MUSE_EC_SOURCE, pin=MUSE_EC_PIN, count=2600)
ROSTERS += MUSE_EC_ROSTERS
MUSE_STUDIES += MUSE_EC_ROSTERS


# Poet 1003. A reviewed roster identifies requests. It does not authorize a draw.
MUSE_RG_SOURCE = "dddfab6e4575eede384293b9408c4dca0ef38c47"
MUSE_RG_PIN = "78ec137b418eaed882c9699164f02613e85aec1a1e5df8f6712a99ba020376fe"
MUSE_RG_FILE = FACILITY_FILE.with_name("muse-rg-1003-rosters.json")
MUSE_RG_ROSTERS = muse_study_rosters(
    MUSE_RG_FILE, ROSTERS, stem="RG", source=MUSE_RG_SOURCE, pin=MUSE_RG_PIN, count=2880)
ROSTERS += MUSE_RG_ROSTERS
MUSE_STUDIES += MUSE_RG_ROSTERS


# Poet 1008. A reviewed roster identifies requests. It does not authorize a draw.
MUSE_BN_SOURCE = "48d576c2aa0f108cd4a50c19356a342625ca87d3"
MUSE_BN_PIN = "20c95b751ba05680cc0a423f1933edf7028be0261905c2d67ac07bd231ff4435"
MUSE_BN_FILE = FACILITY_FILE.with_name("muse-bn-1008-rosters.json")
MUSE_BN_ROSTERS = muse_study_rosters(
    MUSE_BN_FILE, ROSTERS, stem="BN", source=MUSE_BN_SOURCE, pin=MUSE_BN_PIN, count=1140)
ROSTERS += MUSE_BN_ROSTERS
MUSE_STUDIES += MUSE_BN_ROSTERS
