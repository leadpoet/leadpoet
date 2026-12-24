-- Preserve selections and the independent release gate. A permanently
-- zero-width evaluation cannot reserve any funding ahead of a lower rank.
-- Match the worker and the private queue reader (1025). Live leases and
-- terminal draws remain excluded from unissued by the existing job check.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='4s';
SET LOCAL statement_timeout='30s';
SELECT pg_advisory_xact_lock(hashtextextended('collection_refill:finney:71',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));

DO $patch$
DECLARE
 f constant regprocedure:='public.collection_held_evaluation_draws_v1()'::regprocedure;
 prior constant text:=$old$CROSS JOIN LATERAL unnest(r.eligible_slots) s(slot)
 ), held AS ($old$;
 revised constant text:=$new$CROSS JOIN LATERAL unnest(r.eligible_slots) s(slot)
   WHERE b.batch_id NOT IN (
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
   )
 ), held AS ($new$;
 body text; attrs jsonb; schema_acl aclitem[]; had_create boolean;
BEGIN
 SELECT pg_get_functiondef(p.oid),to_jsonb(p)-'prosrc' INTO STRICT body,attrs
 FROM pg_proc p WHERE p.oid=f AND p.proowner='lab_arena_owner'::regrole AND NOT p.prosecdef;
 IF cardinality(string_to_array(body,revised))=2 AND strpos(body,prior)=0 THEN RETURN; END IF;
 IF cardinality(string_to_array(body,prior))<>2 OR strpos(body,revised)>0
    OR strpos(body,'WHERE NOT EXISTS (SELECT FROM released r WHERE (r.batch_id,r.slot)=(u.batch_id,u.slot))')=0
 THEN RAISE EXCEPTION 'unexpected evaluation funding gate'; END IF;
 SELECT nspacl,has_schema_privilege('lab_arena_owner','public','CREATE')
 INTO STRICT schema_acl,had_create FROM pg_namespace WHERE nspname='public';
 IF NOT had_create THEN GRANT CREATE ON SCHEMA public TO lab_arena_owner; END IF;
 EXECUTE replace(body,prior,revised);
 IF NOT had_create THEN REVOKE CREATE ON SCHEMA public FROM lab_arena_owner; END IF;
 IF pg_get_functiondef(f) IS DISTINCT FROM replace(body,prior,revised)
    OR (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid=f) IS DISTINCT FROM attrs
    OR (SELECT nspacl FROM pg_namespace WHERE nspname='public') IS DISTINCT FROM schema_acl
 THEN RAISE EXCEPTION 'funding gate or authority changed unexpectedly'; END IF;
END $patch$;
COMMIT;
