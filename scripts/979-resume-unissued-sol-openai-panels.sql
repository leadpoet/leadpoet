-- Continue the original Opus/Sol comparison in Poet-26B docs/component-gap-read.md after 972.
-- Preserve the original 50-unit boundaries. Azure started P10 slots 0-30, P9 and P8 slots 0-1.
-- Include failures in that exclusion. The two route canaries for each panel are already separate.
-- These are synthetic, safety-retained evaluation inputs only. No new selection or training rights.
-- Before each selection, count both routes, Opus, reservations and projected cost against the
-- existing $63.08 provider / $82 emission limit. Use scripts.collection_p_panel plan --scope slots:A-B.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';

DO $approve$
DECLARE
 pair record;
 receipt record;
BEGIN
 -- Fail closed if a legacy roster acquired more jobs, or changed the unit order.
 FOR pair IN SELECT * FROM (VALUES
   ('pool-103d44ceb5164db9907715929798a3783192fc56c56188a345607fda3ca887c3',
    'pool-34ade4f73a68da883146e45f12344aec339d06d005f079a79e8d5cc739cca1a4',31),
   ('pool-f00e2fa7009f4cad753c9c3bf0b885f7c0e5ee04e537ae59bbb92e81387ccab8',
    'pool-fab0aa601bdcb816cec47606ce53d7f3b20507a83dfb2b8be589d93449fa560b',2),
   ('pool-ccaa8ebf8a38a0b23f05eb02a6022f79de987bb033693da35bbd75ee5ddf8ca8',
    'pool-b3462b9490daa24c71cd8eb979fd6e7a0d3ab9253a4b6bbd10cac5d8714ce62e',2)
 ) AS panels(legacy, replacement, first_slot) LOOP
   IF NOT EXISTS (
     SELECT FROM public.collection_batches a
     JOIN public.collection_batches b ON b.batch_id=pair.replacement
     JOIN public.collection_evaluation_rosters e ON e.batch_id=b.batch_id
     WHERE a.batch_id=pair.legacy AND a.scenario_ids=b.scenario_ids AND a.models=b.models
       AND e.route_map='{"openai/gpt-6.2-sol":"openai"}'::jsonb
       AND public.collection_evaluation_canary_complete_v1(b.batch_id)
   ) OR EXISTS (
     SELECT FROM public.collection_jobs WHERE batch_id=pair.legacy AND slot>=pair.first_slot
   ) THEN RAISE EXCEPTION 'Sol panel history or canary differs from the reviewed scope'; END IF;
 END LOOP;

 FOR receipt IN SELECT * FROM (VALUES
   ('5b6850d60481480942d317f01533c40ffa9991fbbe640c1e760a32e115044548',
    'SN71 P-panel GPT-6.2-Sol openai route contact-P10 slots 31-51, safety retention in effect, synthetic inputs, evaluation only',21),
   ('7bb31859c5f6853fa95f0416dd70bcb398da547059c4ebd687909874460a29b5',
    'SN71 P-panel GPT-6.2-Sol openai route contact-P10 slots 52-101, safety retention in effect, synthetic inputs, evaluation only',50),
   ('2ce1fd66edfbde50bd695568b4b2b29f9c56631b1f9ab2e703090ecb99b93b71',
    'SN71 P-panel GPT-6.2-Sol openai route contact-P10 slots 102-151, safety retention in effect, synthetic inputs, evaluation only',50),
   ('9f92875028f56b2863a6a809a1600b2758e6492fd6cc9b7d63cdafd92c782579',
    'SN71 P-panel GPT-6.2-Sol openai route contact-P10 slots 152-199, safety retention in effect, synthetic inputs, evaluation only',48),
   ('2cd825a131155e76ca6e959a1d91168069d8db0a42bd7975f42eed3c073f4301',
    'SN71 P-panel GPT-6.2-Sol openai route contact-P9 slots 2-51, safety retention in effect, synthetic inputs, evaluation only',50),
   ('59f55e96566f60fe1fc2501db543d38b99368a25dc5424faf8c3ff84eadc3da9',
    'SN71 P-panel GPT-6.2-Sol openai route contact-P9 slots 52-101, safety retention in effect, synthetic inputs, evaluation only',50),
   ('4f21d27eed7a22e82ba27989b6582dbc85b7e06deb29e08039bb3a54dd00f411',
    'SN71 P-panel GPT-6.2-Sol openai route contact-P9 slots 102-151, safety retention in effect, synthetic inputs, evaluation only',50),
   ('58933a17d9235a6186b993d714d7270a3aca3a2d82ee1510f72dc16aed6623e1',
    'SN71 P-panel GPT-6.2-Sol openai route contact-P9 slots 152-199, safety retention in effect, synthetic inputs, evaluation only',48),
   ('3eee055668d01b8ca08045cf9bb206c3954084766278d48f25d3a4cdd8c92f6f',
    'SN71 P-panel GPT-6.2-Sol openai route heldout-P8 slots 2-51, safety retention in effect, synthetic inputs, evaluation only',50),
   ('03e7f7835d343473412f6fd666d513ebdb9bd7daa05e8d2e32032a1039db723b',
    'SN71 P-panel GPT-6.2-Sol openai route heldout-P8 slots 52-101, safety retention in effect, synthetic inputs, evaluation only',50),
   ('14d939c3fab94fad209324edd3b91e0f4deac5614e05e4e1a6c4aa20fd6dddb2',
    'SN71 P-panel GPT-6.2-Sol openai route heldout-P8 slots 102-151, safety retention in effect, synthetic inputs, evaluation only',50),
   ('b3f7823f5dd41aab34f98298f27e4523d9ef3ce4dbb77a349c0b07b0dd5e0d3c',
    'SN71 P-panel GPT-6.2-Sol openai route heldout-P8 slots 152-199, safety retention in effect, synthetic inputs, evaluation only',48)
 ) AS receipts(digest, label, slots) LOOP
   INSERT INTO arena_ops.approved_scopes(scope_sha256,purpose,slot_count,max_spend_microusd)
   VALUES (receipt.digest,receipt.label,receipt.slots,receipt.slots*300000::bigint)
   ON CONFLICT (scope_sha256) DO NOTHING;
   IF NOT EXISTS (
     SELECT FROM arena_ops.approved_scopes WHERE scope_sha256=receipt.digest
       AND enabled AND purpose=receipt.label AND slot_count=receipt.slots
       AND max_spend_microusd=receipt.slots*300000::bigint
   ) THEN RAISE EXCEPTION 'Sol batch approval differs from its reviewed receipt'; END IF;
 END LOOP;
END $approve$;
COMMIT;
