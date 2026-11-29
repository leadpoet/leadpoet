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


@pytest.mark.parametrize("family,registry", [
    ("P9", "sha256:bc01e547f16ce7869fda052cebcd44757f21179dd401a5ee28580c16921c0aa2"),
    ("P10", "sha256:fa96858329a26c2cddd8d9c0371180651132b8953091a77b0a9091e6357a01c7"),
])
def test_second_desk_requires_verified_pass_and_clean_source(family, registry):
    from lab_arena.collection_training_eligibility import row_training_exclusion
    from lab_arena.collection_programs import program, program_entry

    pg = program("C1", family, "base", registry_sha256=registry)
    assert program_entry(pg)["builder"] == "029d712842a754e34a3112a112bf0dd59cd965a5"
    record = dict(scenario_id=family+"-s10000003", experiment={"program": pg, "role": "expert"},
                  verified_complete=True, verified_task_pass=True, payment_eligible=True)
    assert row_training_exclusion(record) is None
    reason = "unstated_exact_citation_rule"
    assert row_training_exclusion(dict(record, verified_task_pass=False)) == reason
    assert row_training_exclusion(dict(record, verified_task_pass=None, verified_complete=False)) == reason
    assert row_training_exclusion(dict(record, experiment={"program": pg, "role":"continuation"})) == reason
    for safe in (program("C1", family, "base"), {}):
        assert row_training_exclusion(dict(record, experiment={"program": safe}, verified_task_pass=False)) is None

@pytest.mark.parametrize("wrong", [None, "unsafe_contact_left_active"])
def test_second_desk_retains_a_complete_independent_decision_failure(wrong):
    from lab_arena.collection_training_eligibility import CITATION_RULE, row_training_exclusion
    from lab_arena.collection_programs import program

    registry = "sha256:fa96858329a26c2cddd8d9c0371180651132b8953091a77b0a9091e6357a01c7"
    exp = {"program": program("C1", "P10", "base", registry_sha256=registry), "role":"expert"}
    credits = {"complete":1, "dispositions":0, "evidence":1, "access":1}
    grade = {"credits":credits, "score":0.75, "hard_fail":wrong}
    row = dict(scenario_id="P10-s10000127", experiment=exp, verified_complete=True,
               verified_task_pass=False, native_grade=grade)
    assert row_training_exclusion(row) is None
    for field in ("complete", "access", "evidence"):
        assert row_training_exclusion(dict(row,native_grade={**grade,"credits":{**credits,field:0}})) == CITATION_RULE
    assert row_training_exclusion(dict(row,verified_complete=False)) == CITATION_RULE
    assert row_training_exclusion(dict(row,experiment={**exp,"role":"continuation"})) == CITATION_RULE
    assert row_training_exclusion(dict(row,training_exclusion="privacy_hold")) == "privacy_hold"
