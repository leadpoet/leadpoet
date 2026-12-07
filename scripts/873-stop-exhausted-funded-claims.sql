-- A priced caller can lose the last selected slot after its model preview.
-- Reuse 862's live exhaustion proof under the funded writer, after lease
-- replay, expiry and route validation. Never cache a selection or a balance.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='4s';
SET LOCAL statement_timeout='25s';
SELECT pg_advisory_xact_lock(hashtextextended('lab-arena-claim-control',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));
DO $patch$
DECLARE
 fn regprocedure:='public.collection_governed_claim_v1(uuid,text,text,text,text,jsonb,jsonb,jsonb,jsonb,text,text,bigint,jsonb)'::regprocedure;
 attrs jsonb; digest text; expected text; definition text; prior_acl aclitem[]; had_create boolean;
 prior constant text:='IF shared_model_preview AND EXISTS (';
 revised constant text:='IF established_admission AND EXISTS (';
BEGIN
 SELECT pg_get_functiondef(fn),to_jsonb(p)-'prosrc',encode(sha256(convert_to(p.prosrc,'UTF8')),'hex')
 INTO STRICT definition,attrs,digest FROM pg_proc p
 WHERE p.oid=fn AND p.proowner='lab_arena_owner'::regrole AND p.prosecdef AND p.provolatile='v';
 -- Both sides of the separately authorized 871/872 teacher rollout.
 SELECT installed INTO STRICT expected FROM (VALUES
   ('7eac94ac53d0fa9e0d62374ca1908fac97d807e7ba6e44d83dcc779b576f790e','41215c40326fb96baf41e28d90e2f9101e811c4ed041c502d340600b848f0721'),
   ('e8b13a396030eb33dfb4084874270a7b2bce88c036bc6b406bde312e3a285947','a98e183dd2d1d22465e3bc15c17f6133bff13f4ab10c46ba96be852dddeec8bb')
 ) AS supported(original,installed) WHERE digest IN(original,installed);
 IF digest=expected THEN RETURN; END IF;
 IF cardinality(string_to_array(definition,prior))<>2 THEN
   RAISE EXCEPTION 'unexpected selected-slot exhaustion guard';
 END IF;
 SELECT nspacl,has_schema_privilege('lab_arena_owner','public','CREATE')
 INTO STRICT prior_acl,had_create FROM pg_namespace WHERE nspname='public';
 GRANT CREATE ON SCHEMA public TO lab_arena_owner;
 EXECUTE replace(definition,prior,revised);
 IF NOT had_create THEN REVOKE CREATE ON SCHEMA public FROM lab_arena_owner; END IF;
 IF NOT EXISTS (SELECT FROM pg_proc p WHERE p.oid=fn AND to_jsonb(p)-'prosrc'=attrs
                AND encode(sha256(convert_to(p.prosrc,'UTF8')),'hex')=expected)
    OR (SELECT nspacl FROM pg_namespace WHERE nspname='public') IS DISTINCT FROM prior_acl
 THEN RAISE EXCEPTION 'funded claim definition or privileges changed unexpectedly'; END IF;
END $patch$;
COMMIT;
