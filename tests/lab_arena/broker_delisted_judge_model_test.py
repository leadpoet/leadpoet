"""A frozen round still settles costs after the live catalogue drops a judge model.

Round policy is frozen; the provider's price list is fetched live at boot. When
a judging model a closed round pinned leaves that list, building the round's
broker must still succeed, or every later cost reconciliation for that round
stops. Dispatch keeps refusing the unpriced model.
"""
import pytest
from lab_arena import broker

PRICED = 'google/gemini-2.5-flash'
DELISTED = 'openai/gpt-4o-mini-2024-07-18'


def price_table(*models):
    return {
        'schema_version': broker.PRICE_TABLE_SCHEMA_VERSION,
        'fetched_at': '2026-12-02T07:08:06Z',
        'source': 'https://openrouter.ai/api/v1/models',
        'models': {model: {component: '0.000001' for component in broker.PRICED_COMPONENTS}
                   for model in models},
    }


def build(judge_models):
    return broker.Broker(store=object(), key_for=lambda _provider: 'k',
                         price_table=price_table(PRICED), judge_models=judge_models,
                         transport=object())


def test_broker_builds_when_a_frozen_judge_model_is_no_longer_priced():
    built = build({'role_batch_check': DELISTED, 'role_pairwise': PRICED})
    assert DELISTED in built._judge_models and PRICED in built._judge_models


def test_a_delisted_judge_model_still_cannot_be_dispatched():
    built = build({'role_batch_check': DELISTED})
    with pytest.raises(broker.BrokerError, match='model_not_allowed'):
        built._openrouter_parameters({'model': DELISTED}, kind='score')
    with pytest.raises(broker.BrokerError, match='model_not_allowed'):
        built._openrouter_parameters({'model': DELISTED}, kind='execute')


def test_a_priced_judge_model_is_unaffected():
    built = build({'role_batch_check': PRICED})
    normalized, _ = built._openrouter_parameters(
        {'model': PRICED, 'messages': [{'role': 'user', 'content': 'control'}], 'max_tokens': 1},
        kind='score')
    assert normalized['model'] == PRICED
