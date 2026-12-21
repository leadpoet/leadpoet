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
