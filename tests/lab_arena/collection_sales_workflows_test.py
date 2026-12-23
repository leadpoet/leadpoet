"""Public toy cases only. The private pack is exercised separately by its custodian."""

from hashlib import sha256

import pytest

from lab_arena import collection_sales_workflows as sales, ranked_campaign as ranked


def test_refuse_unpinned_study():
    with pytest.raises(ValueError, match="study differs"):
        sales.SalesWorkflows(b"{}", b"{}")


@pytest.mark.parametrize(
    "text",
    [
        '{"count":true}',
        '{"count":1.0}',
        '{"count":NaN}',
        '{"count":1,"count":1}',
        '{"count":1,"extra":null}',
        "[]",
        "null",
        "1",
        "bad",
        '{"count":"1"}',
    ],
)
def test_exact_field_and_type(text):
    turn = {"checks": {"count": {"mode": "exact", "expected": ranked.digest(1)}}}
    assert not sales._continues(turn, text)
    assert sales._continues(turn, '{"count":1}')


def test_set_and_writing():
    turn = {
        "checks": {
            "x": {"mode": "set", "expected": ranked.digest(["a", "b"])},
            "y": {"mode": "writing", "limit": 2},
        }
    }
    assert sales._continues(turn, '{"x":["b","a"],"y":"Next week"}')
    for x, y in [(["b", "a", "a"], "ok"), (["a", "b"], "   "), (["a", "b"], "three words here")]:
        assert not sales._continues(turn, ranked.wire_bytes(dict(x=x, y=y)))


def test_scopes_and_turn_admission(monkeypatch):
    model = "thinkingmachines/inkling-2-mini"
    turn = dict(
        user="Choose a count.",
        checks={"count": dict(mode="exact", expected=ranked.digest(1))},
        schema=dict(
            type="object",
            properties={"count": {"type": "integer"}},
            required=["count"],
            additionalProperties=False,
        ),
    )
    cases = [
        dict(id=str(i), wave=1, turns=[dict(turn, user=f"Pick {i}."), dict(turn, user="Reconsider.")])
        for i in range(6000)
    ]
    raw = ranked.wire_bytes(
        dict(
            cases=cases,
            assignments={model: [str(i) for i in range(len(cases))]},
            system="A toy game.",
            suite="test",
        )
    )
    plan = ranked.wire_bytes(
        dict(
            suite_sha256="test",
            arms=[
                dict(
                    model=model,
                    revision=ranked.REVISIONS[model],
                    policy=ranked.provider_policy(model),
                    per_turn_provider_microusd=[1489, 1802],
                )
            ],
        )
    )
    monkeypatch.setattr(sales, "TEMPLATES", sha256(raw).hexdigest())
    monkeypatch.setattr(sales, "DESIGN", sha256(plan).hexdigest())
    study = sales.SalesWorkflows(raw, plan)
    job = dict(study._slots["0"], reward_rate_bps=13000)
    study.check_slot("0", job)
    for change in (dict(slot=False), dict(attempt=2), dict(reward_rate_bps=12500), dict(budget_microusd=1)):
        with pytest.raises(ValueError):
            study.check_slot("0", dict(job, **change))
    body = study.next_body("0", wave=1, job=job, exchanges=[], identity=None)
    assert len(body["messages"]) == 2
    assert "Reconsider" not in str(body)
    with pytest.raises(ValueError, match="continuation"):
        study.check_claim("0", dict(assistant_history=['{"count":0}']))
    with pytest.raises(ValueError, match="registered wire"):
        study.check_claim("0", dict(assistant_history=['{"count":1}'], request_hash=ranked.digest(body)))


def test_sales_readiness_cannot_be_bypassed_by_renaming_the_scope(monkeypatch):
    import json
    from scripts import collection_evaluation_readiness as ready, queue_priority
    from lab_arena.collection_sales_index import BATCHES

    from lab_arena.collection_sales_index import PILOT, ORIGINAL_LATER, CORRECTED_LATER
    assert len(BATCHES) == 150
    assert len(PILOT) == 30 and sum(PILOT.values()) == 600
    for later in (ORIGINAL_LATER, CORRECTED_LATER):
        assert len(later) == 60 and sum(later.values()) == 5400
        assert len(PILOT | later) == 90
    assert set(ORIGINAL_LATER).isdisjoint(CORRECTED_LATER)
    batch = next(iter(BATCHES))
    assert len(ready._sales_commitments([batch])) == BATCHES[batch]
    monkeypatch.setattr(queue_priority, "_ready_batches", lambda ids: ids)
    receipt = json.dumps({"scope": "different", "slots": [[batch]]})
    assert queue_priority._guard([(receipt, 2)], True) == {batch}
    unknown = "pool-" + "f" * 64
    with pytest.raises(ValueError, match="separately"):
        ready._sales_commitments([batch, unknown])
    with pytest.raises(queue_priority.QueuePriorityError, match="Unknown Sales"):
        queue_priority._guard(
            [(json.dumps({"scope": "sales-1000-dev1-test", "slots": [[unknown]]}), 2)], True
        )


def test_public_sales_index_matches_disabled_registration():
    import json
    from pathlib import Path
    from lab_arena.collection_sales_index import BATCHES
    from lab_arena.collection_experiment import load_experiment

    migration = Path(__file__).resolve().parents[2] / "scripts" / "1058-sales-1000-disabled.sql"
    rows = [json.loads(line) for line in migration.read_text().split("$pins$")[1].splitlines()]
    from lab_arena.collection_sales_index import PILOT, ORIGINAL_LATER
    assert PILOT | ORIGINAL_LATER == {row["bid"]: row["slots"] for row in rows}
    assert sum(row["slots"] * row["depth"] for row in rows) == 11076
    with pytest.raises(ValueError, match="unregistered sales"):
        load_experiment({"schema": "sales-1000-dev1", "cases": []}, "")


def test_partial_continuation_cannot_fall_back(tmp_path):
    correction = tmp_path / (sales.SCHEMA + "-category")
    correction.mkdir(mode=0o700)
    with pytest.raises((OSError, ValueError)):
        sales.installed(tmp_path)
    original = tmp_path / sales.SCHEMA
    original.mkdir(mode=0o700)
    for filename in ("templates.json", "design.json"):
        (original / filename).write_bytes(b"{}")
        (correction / filename).write_bytes(b"{}")
        (correction / filename).chmod(0o600)
        (original / filename).chmod(0o600)
    with pytest.raises(ValueError, match="sales study differs"):
        sales.installed(tmp_path)
    linked = tmp_path / "linked"
    linked.mkdir()
    (linked / correction.name).symlink_to(correction)
    with pytest.raises(ValueError, match="invalid sales continuation"):
        sales.installed(linked)
