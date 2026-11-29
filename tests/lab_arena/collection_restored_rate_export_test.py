"""A higher prospective reward never loses data from an older signed grant."""
import json
from zipfile import ZipFile

import pytest
from types import SimpleNamespace
from uuid import UUID, uuid4
from bittensor_wallet import Keypair

from lab_arena import contracts
from lab_arena.collection_experiment_export import write_dataset
from lab_arena.collection_intake import SCOPE, scope_id
from lab_arena.collection_pool import POOL_TERMS_BY_RATE
from tests.lab_arena.collection_judge_test import PROMPT
from tests.lab_arena.collection_pool_worker_test import pool_fixture, pool_raw, scripts_for, simulation


@pytest.mark.parametrize('signed_rate,job_rate,allowed', [(12500,15000,True), (13000,15000,True), (13000,13000,True), (15000,13000,False), (13000,12500,False)])
def test_export_uses_signed_minimum_and_recorded_assignment_rate(signed_rate, job_rate, allowed):
    from lab_arena.collection_trajectories import verified_grants
    from lab_arena.collection_pool import POOL_SCOPE, POOL_TERMS_HASH
    key = Keypair.create_from_uri('//RestoredRateExport')
    signed = contracts.build_signed_request(
        scope=SCOPE['register'], round_id=scope_id('live'), hotkey=key.ss58_address,
        body={'task_scope':POOL_SCOPE, 'terms_sha256':POOL_TERMS_BY_RATE[signed_rate][1],
              'spend_limit_microusd':100000, 'priority':1, 'credentials_sha256':'sha256:'+'a'*64},
        timestamp=2, sign_message=lambda m:key.sign(m).hex())
    job = dict(job_id=str(uuid4()), miner_hotkey=key.ss58_address, reward_rate_bps=job_rate)
    evidence = dict(job_id=job['job_id'], consent=signed, spend_limit_microusd=100000, priority=1,
                    mode='live',miner_hotkey=key.ss58_address,registration_id=str(UUID(hex=signed['request_id'])),
                    unresolved=0,generator_calls=1,miner_cost_microusd=101)
    database = SimpleNamespace(rpc=lambda name,args:[evidence])
    def check():
        return verified_grants(database, 'pool-'+'a'*64, [job], mode='live', scope=POOL_SCOPE, digest=POOL_TERMS_HASH)
    if allowed:
        assert check()[job['job_id']] == evidence
    else:
        with pytest.raises(ValueError,match='below its signed standing terms'):
            check()


def test_original_130_grant_exports_completed_150_work_without_changing_consent(pool_fixture, tmp_path):
    env = pool_fixture
    env.consent = contracts.build_signed_request(
        scope=SCOPE['register'], round_id=scope_id('live'), hotkey=env.key.ss58_address,
        body={**env.consent['body'], 'terms_sha256': POOL_TERMS_BY_RATE[13000][1]},
        timestamp=2, sign_message=lambda m: env.key.sign(m).hex(),
    )
    original = dict(env.consent)
    env.assignment_rate = 15000
    good, bad = scripts_for(env, 'P9')
    spec = simulation(env, pool_raw(repeats=2), [good, bad])
    path = tmp_path / 'restored150.zip'
    write_dataset(spec, env.db, env.objects, path, full_trajectories=True, prompt=PROMPT)
    assert env.consent == original
    with ZipFile(path) as archive:
        for i, job in enumerate(env.jobs):
            row = json.loads(archive.read('trajectories/' + job['job_id'] + '.jsonl'))
            assert row['terms_sha256'] == POOL_TERMS_BY_RATE[13000][1]
            assert row['reward_rate_bps'] == 15000
            assert row['payment_eligible'] and row['verified_task_pass'] is (i == 0)
            assert row['earned_target_microusd'] == job['price_microusd']
    env.jobs[0]['reward_rate_bps'] = 12500
    with pytest.raises(ValueError, match='below its signed standing terms'):
        write_dataset(spec, env.db, env.objects, tmp_path / 'downgraded.zip', full_trajectories=True, prompt=PROMPT)
