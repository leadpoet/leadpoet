import pytest

from lab_arena.collection_training_eligibility import training_exclusion


P9 = "sha256:dbd16488760b192b79e2762b9fa1f967c8b37a8a6d58d5928e0d40fb425a53d0"
P10 = "sha256:9d68e74d091899fc613453b7a941050421cc7994f34979e55442c8662c338936"


@pytest.mark.parametrize("family,registry,coherent", [("P9", P9, 145), ("P10", P10, 8)])
def test_original_registered_desks_keep_only_certified_exact_world_draws(family, registry, coherent):
    program = {"sandbox": family, "registry_sha256": registry}
    for band in (1, 2, 3):
        seed = band * 10_000_000
        assert training_exclusion(program, f"{family}-s{seed + coherent}") is None
        for ordinal in (0, 52, 200, 252, 400, 452):
            assert training_exclusion(program, f"{family}-s{seed + ordinal}") == "retired_desk_policy_state_conflict"
        assert training_exclusion(program, f"{family}-s{seed + coherent + 200}") == "retired_desk_policy_state_unverified"
    assert training_exclusion(program, f"{family}-s{40_000_000 + coherent}") is not None
    assert training_exclusion({}, f"{family}-s81000") is None
    assert training_exclusion(dict(program, registry_sha256="sha256:" + "1" * 64), f"{family}-s10000000") is None
    assert training_exclusion({"sandbox": "P7", "registry_sha256": "sha256:" + "2" * 64}, "P7-s10000000") is None
