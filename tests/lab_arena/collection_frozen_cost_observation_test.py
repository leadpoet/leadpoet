from copy import deepcopy

import pytest

from lab_arena import contracts
from lab_arena.collection_research import original_example_hash


def example(at):
    row = {"run_id":"native-run","competition_cost_eligibility":{
        "observed_at":at,"eligible":True,"competition_sourcing_microusd":7001,"policy":"accepted"},
        "companies":[{"company":"Example"}],"native_judgment":{"score":41}}
    row["example_hash"] = contracts.document_hash(row)
    return row


def test_exact_original_digest_on_a_fresh_read():
    old = example("2026-12-02T12:00:00+00:00")
    now = example("2026-12-02T13:00:00+00:00")
    result = original_example_hash(now, old["competition_cost_eligibility"]["observed_at"])
    assert result == old["example_hash"] and now["example_hash"] != result
    assert now["competition_cost_eligibility"]["observed_at"] == "2026-12-02T13:00:00+00:00"
    assert original_example_hash(now, None)==now["example_hash"]


@pytest.mark.parametrize("field,value", [("eligible",False),("competition_sourcing_microusd",7002),("policy","other")])
def test_material_changes_still_change_the_frozen_identity(field,value):
    old = example("2026-12-02T12:00:00+00:00")
    new = deepcopy(old)
    new["competition_cost_eligibility"].update(observed_at="2026-12-02T12:02:00+00:00")
    new["competition_cost_eligibility"][field]=value
    assert original_example_hash(new, old["competition_cost_eligibility"]["observed_at"])!=old["example_hash"]
    new=deepcopy(old);new["native_judgment"]["score"]+=1
    new["competition_cost_eligibility"]["observed_at"]="2026-12-02T15:21:00+00:00"
    assert original_example_hash(new,old["competition_cost_eligibility"]["observed_at"])!=old["example_hash"]


def test_missing_observed_snapshot_cannot_match_a_timestamped_reference():
    old=example("2026-12-02T12:00:00+00:00")
    missing=deepcopy(old); missing["competition_cost_eligibility"].pop("observed_at")
    assert original_example_hash(missing, old["competition_cost_eligibility"]["observed_at"]) is None
