-- Read-side only. Count GLM 5.3 Flash's finished inceptron/fp8 contact-P10 roster (serving_glm53flash_inceptron_p10,
-- migration 1009) as a retired panel in queue depth, as the worker does since migration 1024 registered its failed
-- slots' retry roster (serving_glm53flash_inceptron_p10_r2; collection_p_panel_spec.RETIRED_STAGES). Same function as
-- 1019 otherwise: only its retired batch list grows by this one ID. Changes no row, roster, approval or job.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='4s';
SET LOCAL statement_timeout='30s';

DO $patch$
DECLARE
 f constant regprocedure:='arena_ops.collection_queue_pending_v1(jsonb,boolean)'::regprocedure;
 body text; attrs jsonb;
 old_list constant text:=$old$
     'pool-02abe1e56c7ad504e72231c199a5f3985f59c6e046d660d5493d5269a542b5d1',
     'pool-038100f43542b526af4290e97f3c97d9b7dc1f8119602a2be2c11b1fbaa1a3d0',
     'pool-103d44ceb5164db9907715929798a3783192fc56c56188a345607fda3ca887c3',
     'pool-2ebcf9f4ee31b7326a5d38f181db49fd8e91effdf0bda0ed083f53de5ae7cbdd',
     'pool-31e0dbb9839e216de5299f6282190fa93d97f735d53e5dd66ca2b40b861a03e8',
     'pool-3bb0450c9b895b7c2d8e14f073c82a5c67314417e5926d336d3a9d47ea53435e',
     'pool-5878b8a90f01476cbfd4a0b44ef4dfcefbb7365728e9cc1e13b700bb71e34214',
     'pool-60822a4659eb71458041003014fab8b6358e8d86b14b973c1b5287971e23abc9',
     'pool-660559d719d7f6ab73e337dc951ab01f315d96cfbf84b37bfdc4cdbbd661df94',
     'pool-6fe098647b2c994bf9aa91c44d91568be99d1cec7684b863c94dfe56c5e4b68a',
     'pool-70f11540f14c6015ee0d416ff59f10f977d0e3080f2df94dedc41c6a0fa491ca',
     'pool-710344aa8255c6f10c8c89131fbb56ede0953cc6897469c74824ee434d0b9f7b',
     'pool-819ba58a5b25924049ada54cc994e18460be685379d93f8d0d41a31c8df4f514',
     'pool-8f887f6bc2387430a199412479199e39e05f3e649e55b6855cdb997591b03e23',
     'pool-a0e389b7a76ca3d2d8b0b35ffa90f42a9ef68d0cfd7c5dfc4c955ccd1d71fea1',
     'pool-a3ab46b71c4500fe7b60e3340340151b77c8a14421a242973f8760c07a92a2ba',
     'pool-abb9e95389a9204baad5a89ca83e3a220c3518a898d6ae15430ad7f842eee09a',
     'pool-b4e992855f85d56d6c56cdcb5ef9375e59049c92e3b7da08e533cfded3eb136e',
     'pool-bd586382e54a677d39ec2d186b097b67ac5d00f7d44e96e9251d2876f42ea404',
     'pool-bfd9b2f568f7139d212cd1ece698d3fe3710037403e85a062162bb438665817d',
     'pool-ccaa8ebf8a38a0b23f05eb02a6022f79de987bb033693da35bbd75ee5ddf8ca8',
     'pool-daa04adcad98bc83ab79ede57b71fa77fe01db22fbbbac152f44bd26584487aa',
     'pool-dc4100cc5313f762ab3ee4708570200c298ef99416b5d69779b91714edc39e91',
     'pool-e78384c98b4dbd75eeee8fe50811aff22308b0669c83ed3033e62eb179eec605',
     'pool-f00e2fa7009f4cad753c9c3bf0b885f7c0e5ee04e537ae59bbb92e81387ccab8',
     'pool-f7cf3a33eb2951ce3c1cc7ff5997d9b88d34eb51595153d4c20007223740d6f5',
     'pool-f89710c941b7aa5523ffd82b3d1aacba1a37c36b397ba88dc356e844d8bfd984'
   ) AS retired_batch$old$;
 new_list constant text:=$new$
     'pool-02abe1e56c7ad504e72231c199a5f3985f59c6e046d660d5493d5269a542b5d1',
     'pool-038100f43542b526af4290e97f3c97d9b7dc1f8119602a2be2c11b1fbaa1a3d0',
     'pool-103d44ceb5164db9907715929798a3783192fc56c56188a345607fda3ca887c3',
     'pool-2ebcf9f4ee31b7326a5d38f181db49fd8e91effdf0bda0ed083f53de5ae7cbdd',
     'pool-31e0dbb9839e216de5299f6282190fa93d97f735d53e5dd66ca2b40b861a03e8',
     'pool-3bb0450c9b895b7c2d8e14f073c82a5c67314417e5926d336d3a9d47ea53435e',
     'pool-5878b8a90f01476cbfd4a0b44ef4dfcefbb7365728e9cc1e13b700bb71e34214',
     'pool-60822a4659eb71458041003014fab8b6358e8d86b14b973c1b5287971e23abc9',
     'pool-660559d719d7f6ab73e337dc951ab01f315d96cfbf84b37bfdc4cdbbd661df94',
     'pool-6fe098647b2c994bf9aa91c44d91568be99d1cec7684b863c94dfe56c5e4b68a',
     'pool-70f11540f14c6015ee0d416ff59f10f977d0e3080f2df94dedc41c6a0fa491ca',
     'pool-710344aa8255c6f10c8c89131fbb56ede0953cc6897469c74824ee434d0b9f7b',
     'pool-819ba58a5b25924049ada54cc994e18460be685379d93f8d0d41a31c8df4f514',
     'pool-8f887f6bc2387430a199412479199e39e05f3e649e55b6855cdb997591b03e23',
     'pool-a0e389b7a76ca3d2d8b0b35ffa90f42a9ef68d0cfd7c5dfc4c955ccd1d71fea1',
     'pool-a3ab46b71c4500fe7b60e3340340151b77c8a14421a242973f8760c07a92a2ba',
     'pool-abb9e95389a9204baad5a89ca83e3a220c3518a898d6ae15430ad7f842eee09a',
     'pool-b4e992855f85d56d6c56cdcb5ef9375e59049c92e3b7da08e533cfded3eb136e',
     'pool-bd586382e54a677d39ec2d186b097b67ac5d00f7d44e96e9251d2876f42ea404',
     'pool-bfd9b2f568f7139d212cd1ece698d3fe3710037403e85a062162bb438665817d',
     'pool-ccaa8ebf8a38a0b23f05eb02a6022f79de987bb033693da35bbd75ee5ddf8ca8',
     'pool-daa04adcad98bc83ab79ede57b71fa77fe01db22fbbbac152f44bd26584487aa',
     'pool-dc4100cc5313f762ab3ee4708570200c298ef99416b5d69779b91714edc39e91',
     'pool-e78384c98b4dbd75eeee8fe50811aff22308b0669c83ed3033e62eb179eec605',
     'pool-f00e2fa7009f4cad753c9c3bf0b885f7c0e5ee04e537ae59bbb92e81387ccab8',
     'pool-f7cf3a33eb2951ce3c1cc7ff5997d9b88d34eb51595153d4c20007223740d6f5',
     'pool-f89710c941b7aa5523ffd82b3d1aacba1a37c36b397ba88dc356e844d8bfd984',
     'pool-fca39d3b813ea9f77a973980c597999e9481dad47c75c115198194d34355ffb6'
   ) AS retired_batch$new$;
BEGIN
 SELECT pg_get_functiondef(p.oid),to_jsonb(p)-'prosrc' INTO STRICT body,attrs
 FROM pg_proc p WHERE p.oid=f AND p.proowner='lab_arena_owner'::regrole;
 IF strpos(body,new_list)>0 THEN RETURN; END IF;
 IF cardinality(string_to_array(body,old_list))<>2 THEN RAISE EXCEPTION 'unexpected retired queue list predecessor'; END IF;
 EXECUTE replace(body,old_list,new_list);
 IF (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid=f) IS DISTINCT FROM attrs
 THEN RAISE EXCEPTION 'queue function privileges changed'; END IF;
END $patch$;
COMMIT;
