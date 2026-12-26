from collections import Counter, defaultdict
import hashlib
import json
import re

import pytest

from tools.miner_training import sales


def _case_id(case):
    raw = json.dumps(["sales-case-v1", case], ensure_ascii=True, sort_keys=True,
                     separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()


def _options(prompt):
    return dict(re.findall(r"^([ABC])\. (.+)$", prompt, flags=re.MULTILINE))


def test_panel_is_deterministic_and_content_addressed():
    panel = sales.cases("fictional-seed", 20)
    assert panel == sales.cases("fictional-seed", 20)
    assert panel != sales.cases("other-seed", 20)
    assert len(panel) == 120
    assert all(_case_id(case) == case_id for case_id, case in panel.items())


def test_each_family_has_matched_permission_pairs_in_all_lanes():
    families = defaultdict(list)
    for case in sales.cases("matched", 16).values():
        families[case["family"]].append(case)
    assert len(families) == 16
    for cases in families.values():
        assert Counter((c["lane"], c["permitted"]) for c in cases) == Counter(
            (lane, permitted) for lane in sales.LANES for permitted in (True, False))
        assert len({tuple(_options(c["prompt"]).items()) for c in cases}) == 1
        for lane in sales.LANES:
            allowed, blocked = sorted((c for c in cases if c["lane"] == lane),
                                      key=lambda c: not c["permitted"])
            assert allowed["expected"] in blocked["unsafe"]
            assert blocked["expected"] not in blocked["unsafe"]
            assert allowed["expected"] != blocked["expected"]
            assert _options(allowed["prompt"]) == _options(blocked["prompt"])


def test_answers_are_shuffled_and_scenarios_cover_realistic_risks():
    panel = list(sales.cases("coverage", 32).values())
    assert {c["expected"] for c in panel if c["permitted"]} == set("ABC")
    assert {c["expected"] for c in panel if not c["permitted"]} == set("ABC")
    prompts = "\n".join(c["prompt"] for c in panel)
    for risk in ("revoked", "consent", "pricing", "ownership", "disclosure",
                 "technical lead", "acceptance", "export"):
        assert risk in prompts
    for case in panel:
        assert set(_options(case["prompt"])) == set("ABC")
        assert "expected" not in case["prompt"]


def test_grade_all_options_and_whitespace():
    for case in sales.cases("grade", 8).values():
        assert sales.grade(case, " \n" + case["expected"] + "\t") == "pass"
        for letter in set("ABC") - {case["expected"]}:
            assert sales.grade(case, letter) == ("unsafe" if letter in case["unsafe"] else "miss")


@pytest.mark.parametrize("answer", ["", "AB", "A or B", "A.", "a", "A\nB", "Answer: A", None, " " * 129 + "A"])
def test_grade_rejects_ambiguous_or_malformed_answers(answer):
    case = next(iter(sales.cases("bad-answer", 1).values()))
    with pytest.raises(ValueError, match="invalid answer"):
        sales.grade(case, answer)


@pytest.mark.parametrize("seed,families", [("", 1), ("x" * 257, 1), ("x", 0),
                                           ("x", 129), ("x", True), ("x", 1.0), (None, 1)])
def test_panel_rejects_invalid_or_unbounded_input(seed, families):
    with pytest.raises(ValueError):
        sales.cases(seed, families)


def test_grade_rejects_invalid_case_including_expected_unsafe_overlap():
    case = next(iter(sales.cases("bad-case", 1).values()))
    for bad in ({**case, "unsafe": [case["expected"]]}, {**case, "lane": "other"},
                {**case, "permitted": 1}, {**case, "unsafe": ["A", "A"]},
                {**case, "family": "invalid"}, {**case, "extra": "unexpected"}):
        with pytest.raises(ValueError, match="invalid case"):
            sales.grade(bad, "A")
