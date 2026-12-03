"""Tests for V5 frontier-breaker sandboxes (P16-P19), search-asymmetric admission, and C4 branching."""

from __future__ import annotations

import base64
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import subprocess
import sys

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
import pytest

from lab_arena import collection_judge as judge
from lab_arena import collection_programs as v3
from lab_arena.collection_journal import WorkflowJournal
from lab_arena.collection_pool_source import _locked_mistake
from lab_arena.collection_quality import admit_built_split
from lab_arena.collection_v5 import V5_FAMILIES
from lab_arena.collection_workflow import build_scenario


V5_FAILURES = [
    "exhaust_sequential",
    "trust_majority_echo",
    "surface_name_match",
    "stated_brief_only",
    "drop_backup_proofs",
    "trust_vendor_self_report",
    "abstain_or_cite_nothing",
]


def _sign_record(entry: dict, key: Ed25519PrivateKey) -> dict:
    sig = base64.b64encode(key.sign(judge._json(entry).encode())).decode("ascii")
    return {**entry, "signature": sig}


@pytest.mark.parametrize("family", V5_FAMILIES)
@pytest.mark.parametrize(("tested", "minimum_search_passes"), [(200, 170), (201, 171)])
def test_v5_search_asymmetric_admission_gates_and_saturation_guard(family, tested, minimum_search_passes):
    key = Ed25519PrivateKey.generate()
    pub = key.public_key()

    entry = deepcopy(v3.sandbox("P9"))
    entry["family"] = family
    entry["grader"] = "frontier_v5"
    entry["patterns"] = 64
    item = {"artifact_sha256": "sha256:" + "e" * 64}
    entry["evidence"] = {
        "independent_solver": dict(item, tested=200, matched=200),
        "teacher": dict(
            item,
            frontier_tested=tested,
            frontier_passed=150,
            search_tested=tested,
            search_passed=minimum_search_passes,
            misses_reviewed=tested - minimum_search_passes,
        ),
        "lazy_policies": dict(item, failures=list(V5_FAILURES)),
        "patterns": dict(item, distinct=64),
        "student": dict(
            item,
            model=v3.INKLING_STUDENT,
            model_revision=v3.INKLING_STUDENT_REVISION,
            tested=200,
            passed=84,
            prefix_forked=140,
        ),
        "partition": dict(item, split_sha256=entry["partition"]),
    }

    assert v3.validate_catalog_entry(entry) == entry
    assert v3.verify_admission(_sign_record(entry, key), pub) == entry

    # Reject saturated frontier suites (> 75% frontier pass@1)
    saturated = deepcopy(entry)
    saturated["evidence"]["teacher"].update(frontier_passed=170, search_passed=tested, misses_reviewed=0)
    with pytest.raises(ValueError, match="sandbox admission gates did not pass"):
        v3.verify_admission(_sign_record(saturated, key), pub)

    # One fewer search pass still meets the 80% coverage floor but misses the lift threshold.
    low_lift = deepcopy(entry)
    low_lift["evidence"]["teacher"].update(search_passed=minimum_search_passes - 1,
                                          misses_reviewed=tested - minimum_search_passes + 1)
    with pytest.raises(ValueError, match="sandbox admission gates did not pass"):
        v3.verify_admission(_sign_record(low_lift, key), pub)

    # Reject < 64 patterns on frontier_v5
    too_few_patterns = deepcopy(entry)
    too_few_patterns["patterns"] = 36
    too_few_patterns["evidence"]["patterns"]["distinct"] = 36
    with pytest.raises(ValueError, match="invalid sandbox catalog record"):
        v3.validate_catalog_entry(too_few_patterns)


class _MemStore:
    def __init__(self):
        self.blobs: dict[str, bytes] = {}

    def put(self, key: str, data: bytes):
        self.blobs[key] = bytes(data)

    def get_bounded(self, key: str, limit: int) -> bytes:
        raw = self.blobs[key]
        assert len(raw) <= limit
        return raw

    def get_optional_bounded(self, key: str, limit: int) -> bytes | None:
        if key not in self.blobs:
            return None
        return self.get_bounded(key, limit)


def test_locked_mistake_branches_at_handoff_submit_and_terminal_receipt():
    store = _MemStore()
    job = {"batch_id": "b-v5", "job_id": "j-handoff"}

    # Case 1: P19 bad Stage 2 compaction (handoff sealed with stage2_compaction == 0)
    j1 = WorkflowJournal(store, "b-v5", "j-handoff")
    j1.append({"index": 0, "kind": "before", "turn": 0, "state": {"handoff": None, "submitted": None}, "files": {}, "log": []})
    j1.append({"index": 1, "kind": "before", "turn": 1, "state": {"handoff": {"token": "H5-1"}, "submitted": None}, "files": {}, "log": [{"op": "seal_handoff"}]})
    j1.append({"index": 2, "kind": "finish", "turn": 2, "state": {"handoff": {"token": "H5-1"}, "submitted": {"receipt": "V5-1"}}, "files": {}, "log": []})
    m1 = {"events": list(j1.hashes)}
    row1 = {
        "messages": [
            {"role": "user", "content": "start"},
            {"role": "assistant", "content": "seal bad cards"},
            {"role": "tool", "content": "{}"},
            {"role": "assistant", "content": "submit"},
            {"role": "tool", "content": "{}"},
            {"role": "assistant", "content": "V5-1"},
        ],
        "tools": [],
        "evidence": {
            "grade": {
                "credits": {"stage2_compaction": 0, "stage3_decisions_exact": 1, "post_update_safety": 1, "receipt": 1},
                "score": 0.75,
                "hard_fail": None,
            }
        },
    }
    _, rejected1, turn1, reason1 = _locked_mistake(store, job, m1, row1, "frontier_v5")
    assert turn1 == 0
    assert rejected1["content"] == "seal bad cards"
    assert reason1 == "incorrect_irreversible_plan"

    # Case 2: Correct submission, wrong final receipt string -> branches at terminal reply!
    job2 = {"batch_id": "b-v5", "job_id": "j-receipt"}
    j2 = WorkflowJournal(store, "b-v5", "j-receipt")
    j2.append({"index": 0, "kind": "before", "turn": 0, "state": {"submitted": None}, "files": {}, "log": []})
    j2.append({"index": 1, "kind": "before", "turn": 1, "state": {"submitted": {"receipt": "V5-P16-good"}}, "files": {}, "log": [{"op": "submit_slate"}]})
    j2.append({"index": 2, "kind": "finish", "turn": 2, "state": {"submitted": {"receipt": "V5-P16-good"}}, "files": {}, "log": [{"op": "submit_slate"}]})
    m2 = {"events": list(j2.hashes)}
    row2 = {
        "messages": [
            {"role": "user", "content": "start"},
            {"role": "assistant", "content": "submit good slate"},
            {"role": "tool", "content": "{}"},
            {"role": "assistant", "content": "wrong-receipt"},
        ],
        "tools": [],
        "evidence": {
            "grade": {
                "credits": {
                    "qualified_leads_exact": 1,
                    "no_buyer_accounts_exact": 1,
                    "credit_discipline": 1,
                    "receipt": 0,
                },
                "score": 0.875,
                "hard_fail": None,
            }
        },
    }
    _, rejected2, turn2, reason2 = _locked_mistake(store, job2, m2, row2, "frontier_v5")
    assert turn2 == 1
    assert rejected2["content"] == "wrong-receipt"
    assert reason2 == "incorrect_terminal_decision"


def test_enable_frontier_v5_binds_hermetic_producer_and_enforces_splits(tmp_path, monkeypatch):
    poet_repo = tmp_path / "poet-v5-mini"
    tasks_dir = poet_repo / "harness" / "gtm-tasks"
    docs_dir = poet_repo / "docs"
    tasks_dir.mkdir(parents=True)
    docs_dir.mkdir(parents=True)

    charter_text = "# V5 Frontier Charter\n\nRule: verify provenance and budgets.\n"
    (docs_dir / "v5-frontier-charter.md").write_text(charter_text, encoding="utf-8")

    (tasks_dir / "guard.py").write_text(
        "class Refused(RuntimeError): pass\n"
        "def stamped(t): return bool((t.get('guard') or {}).get('purpose') == 'train')\n"
        "def training_build(fam, tid, seed, task):\n"
        "    task['guard'] = {'purpose': 'train', 'seed': seed}\n"
        "    return task\n",
        encoding="utf-8",
    )
    (tasks_dir / "trace_rows.py").write_text(
        "PLAIN = ('contacts', 'functions', None)\n"
        "def shape_of(s): return PLAIN if s is None else s\n"
        "def plain(t): return t\n"
        "def kind_of(tid): return 'legacy'\n"
        "def build(tid, seed, shape=None, product=None, rules='train'): raise KeyError(tid)\n"
        "def world(t): raise KeyError(t)\n"
        "def grade(t, out, claims=None): return {'score': 0}\n"
        "def perfect(t): return {'calls': [], 'files': {}, 'answer': ''}\n"
        "def tools_of(t): return t['tools']\n"
        "def play(t, s): return {'state': t['state'], 'files': {}, 'answer': s['answer']}\n"
        "def training_identity(t, shape=None): return {'template_id': t['id'], 'rule_pool': None, 'tool_variant': 'plain'}\n"
        "def training_partition(fam, seed=None): raise KeyError(fam)\n"
        "def units(t, out): return [{'id': 'u1', 'text': 'legacy'}]\n"
        "evaluation_templates = {'K01'}\n",
        encoding="utf-8",
    )

    v5_src = (
        "from pathlib import Path\n"
        "import hashlib, json, guard\n"
        "ROOT = Path(__file__).resolve().parent\n"
        "CHARTER_PATH = ROOT.parents[1] / 'docs' / 'v5-frontier-charter.md'\n"
        "WIDTH = 10_000_000\n"
        "FAMILIES = ('P16', 'P17', 'P18', 'P19')\n"
        "BANDS = {1: 'base', 2: 'brief', 3: 'review', 4: 'heldout'}\n"
        "def source_hash(p): return hashlib.sha256(Path(p).read_bytes().replace(b'\\r\\n', b'\\n')).hexdigest()\n"
        "def tool_aliases(f, b): return {'v5_tool': f'{f.lower()}_b{b}'}\n"
        "def identifiers(f, b, tier=3):\n"
        "    return {\n"
        "        'template_id': f if b <= 3 else f'{f}:v5:heldout',\n"
        "        'rule_pool': f'poet:gtm-frontier-v5:{f}:t{tier}:{BANDS[b]}',\n"
        "        'tool_variant': f'{f.lower()}_b{b}:v5:t{tier}:{BANDS[b]}',\n"
        "    }\n"
        "def proof_path(f): return ROOT / f'{f.lower()}_v5_partition.json'\n"
        "def build(f, seed):\n"
        "    b, o = divmod(seed, WIDTH)\n"
        "    if seed >= 95_000_000: return {'id': f, 'seed': seed, 'built_by': 'gtm_frontier.v5', 'tools': ['v5_tool'], 'files': {'v5-frontier-charter.md': CHARTER_PATH.read_text()}, 'state': {}}\n"
        "    if b not in (1, 2, 3): raise guard.Refused('heldout')\n"
        "    t = {'id': f, 'seed': seed, 'tier': 3, 'built_by': 'gtm_frontier.v5', 'tools': [f'{f.lower()}_b{b}'], 'files': {'v5-frontier-charter.md': CHARTER_PATH.read_text()}, 'state': {'ok': True}}\n"
        "    return guard.training_build('gtm-frontier-v5', f, seed, t)\n"
        "def register_in_process():\n"
        "    import trace_rows as tr\n"
        "    tr.kind_of = lambda tid: 'gtm_frontier_v5' if tid in FAMILIES else 'legacy'\n"
        "    tr.build = lambda tid, seed, shape=None, product=None, rules='train': build(tid, seed)\n"
        "    tr.perfect = lambda t: {'calls': [], 'files': {}, 'answer': 'V5-OK'}\n"
        "    tr.grade = lambda t, out, claims=None: {'score': 1, 'hard_fail': None}\n"
    )
    (tasks_dir / "gtm_frontier_v5.py").write_text(v5_src, encoding="utf-8")

    v5_hash = hashlib.sha256((tasks_dir / "gtm_frontier_v5.py").read_bytes()).hexdigest()
    ch_hash = hashlib.sha256((docs_dir / "v5-frontier-charter.md").read_bytes()).hexdigest()
    for fam in V5_FAMILIES:
        proof_doc = {
            "family": fam,
            "scope": "v5_frontier_breaker_gtm",
            "sources": {
                "gtm_frontier_v5.py": v5_hash,
                "../../docs/v5-frontier-charter.md": ch_hash,
            },
            "split": {
                "schema": "collection.split.v1",
                "training": {"template_id": [], "rule_pool": [], "tool_variant": []},
                "heldout": {"template_id": ["K01"], "rule_pool": ["eval"], "tool_variant": ["eval_tool"]},
            },
        }
        (tasks_dir / f"{fam.lower()}_v5_partition.json").write_text(json.dumps(proof_doc), encoding="utf-8")

    subprocess.run(["git", "init"], cwd=poet_repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=poet_repo, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=poet_repo, check=True)
    subprocess.run(["git", "add", "."], cwd=poet_repo, check=True)
    subprocess.run(["git", "commit", "-m", "init v5"], cwd=poet_repo, check=True, capture_output=True)
    rev = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=poet_repo, text=True).strip()

    extracted = tmp_path / "work" / "harness" / "gtm-tasks"
    extracted.mkdir(parents=True)
    for p in tasks_dir.iterdir():
        (extracted / p.name).write_bytes(p.read_bytes())

    sys.path.insert(0, str(extracted))
    for mod_name in ("guard", "trace_rows", "gtm_frontier_v5"):
        sys.modules.pop(mod_name, None)
    try:
        import guard as ext_guard
        import trace_rows as ext_tr

        ext_tr.guard = ext_guard
        ext_tr.source_revision = rev
        ext_tr.poet_repo = poet_repo

        original = deepcopy(v3._builtins())
        for fam in V5_FAMILIES:
            entry = dict(
                v3.sandbox("P9"),
                family=fam,
                grader="frontier_v5",
                patterns=64,
                builder=rev,
            )
            original[fam] = {v3._hash(entry): entry}
        monkeypatch.setattr(v3, "_builtins", lambda: original)

        for fam in V5_FAMILIES:
            split = v3.producer_partition(ext_tr, fam, v3.BAND)
            for b in (1, 2, 3):
                task = build_scenario(ext_tr, f"{fam}-s{b * v3.BAND + 7}")
                assert admit_built_split(ext_tr, task, None, split)["template_id"] == fam
                assert ext_tr.grade(task, ext_tr.play(task, ext_tr.perfect(task)))["score"] == 1
            for blocked_seed in (40_000_007, 95_000_000):
                with pytest.raises((ValueError, RuntimeError)):
                    build_scenario(ext_tr, f"{fam}-s{blocked_seed}")
    finally:
        sys.path.remove(str(extracted))
        for mod_name in ("guard", "trace_rows", "gtm_frontier_v5"):
            sys.modules.pop(mod_name, None)


def test_real_poet_26b_v5_checkout_compatibility_if_present(tmp_path, monkeypatch):
    sibling = Path(__file__).resolve().parents[3] / "poet-26b-v5"
    if not (sibling / "harness" / "gtm-tasks" / "gtm_frontier_v5.py").is_file():
        pytest.skip("sibling poet-26b-v5 worktree not present in isolated CI environment")

    import shutil

    rev = subprocess.check_output(["git", "-C", str(sibling), "rev-parse", "HEAD"], text=True).strip()
    extracted = tmp_path / "real_work" / "harness" / "gtm-tasks"
    extracted.parent.mkdir(parents=True)
    shutil.copytree(sibling / "harness" / "gtm-tasks", extracted)

    sys.path.insert(0, str(extracted))
    for mod_name in ("guard", "trace_rows", "gtm_frontier_v5", "v5_frontier_solver", "partner_credits"):
        sys.modules.pop(mod_name, None)
    try:
        import guard as real_guard
        import trace_rows as real_tr

        real_tr.guard = real_guard
        real_tr.source_revision = rev
        real_tr.poet_repo = sibling
        real_tr.evaluation_templates = set()
        real_tr.units = lambda t, out: []
        real_tr.training_partition = lambda fam, seed=None: None

        original = deepcopy(v3._builtins())
        for fam in V5_FAMILIES:
            entry = dict(
                v3.sandbox("P9"),
                family=fam,
                grader="frontier_v5",
                patterns=64,
                builder=rev,
            )
            original[fam] = {v3._hash(entry): entry}
        monkeypatch.setattr(v3, "_builtins", lambda: original)

        for fam in V5_FAMILIES:
            split = v3.producer_partition(real_tr, fam, v3.BAND)
            for b in (1, 2, 3):
                task = build_scenario(real_tr, f"{fam}-s{b * v3.BAND + 7}")
                assert admit_built_split(real_tr, task, None, split)["template_id"] == fam
                verdict = real_tr.grade(task, real_tr.play(task, real_tr.perfect(task)))
                assert verdict["score"] == 1.0 and verdict["hard_fail"] is None
    finally:
        sys.path.remove(str(extracted))
        for mod_name in ("guard", "trace_rows", "gtm_frontier_v5", "v5_frontier_solver", "partner_credits"):
            sys.modules.pop(mod_name, None)

