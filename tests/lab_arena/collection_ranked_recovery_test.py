"""Check recovery receipts against the missing cases in the original three evaluations."""
from hashlib import sha256
import json

from lab_arena import ranked_campaign as policy
from lab_arena.collection_ranked_spec import plan
from scripts.collection_ranked_prospecting import cli


def test_ranked_recovery_covers_only_missing_targets_after_initial_pairs(tmp_path, capsys):
    # Recover the original scenario, model, repeat and budget, even when the
    # companion model changes. The two opening pairs have separate receipts.
    expected = []
    for name, start in (("sol_sonnet", 55), ("kimi_flash", 20), ("small_nemotron", 42)):
        _, _, rows = plan(**{name: True})
        expected.extend(row[2:] for row in rows[start::2])
    missing = []
    opening = []
    for flag in ("--sonnet-kimi-recovery", "--small-nemotron-recovery"):
        for scope, draws in (("canary", opening), ("remainder", missing)):
            path = tmp_path / (flag + scope)
            assert cli(["plan", flag, "--scope", scope, "--receipt", str(path)]) == 0
            summary = json.loads(capsys.readouterr().out)
            assert sha256(path.read_bytes()).hexdigest() == summary["scope_sha256"]
            rows = json.loads(path.read_bytes())["slots"]
            assert sum(row[-1] for row in rows) == summary["maximum_inference_microusd"]
            assert all(row[0] == summary["batch"] for row in rows)
            draws.extend(row[2:] for row in rows)
    assert sorted(missing) == sorted(expected)
    assert sorted(row[1] for row in opening) == sorted([
        policy.SONNET, policy.KIMI_K31_PRO, policy.INKLING_SMALL, policy.NEMOTRON_SUPER,
    ])
    assert sum(row[-1] for row in opening + missing) == 114_900_000
