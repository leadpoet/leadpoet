-- Stop fully claimed, explicitly selected sandbox packs before the expensive
-- funding read. Preserve model/route validation and idempotent lease responses.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='4s';
SET LOCAL statement_timeout='25s';
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));
DO $patch$
DECLARE
 fn regprocedure:='public.collection_governed_claim_v1(uuid,text,text,text,text,jsonb,jsonb,jsonb,jsonb,text,text,bigint,jsonb)'::regprocedure;
 attrs jsonb; old_digest text; expected text; definition text; prior_acl aclitem[]; had_create boolean;
 prior constant text:=$old$     IF open_lanes>=tier_count THEN RETURN NULL; END IF;$old$;
 revised constant text:=$new$     IF open_lanes>=tier_count THEN RETURN NULL; END IF;
     -- Model previews often arrive after other lanes have taken this pack's last
     -- selected slot. Only the currently selected subset is exhausted: never
     -- mark the frozen batch complete or cache the result across queue changes.
     IF shared_model_preview AND EXISTS (
        SELECT FROM public.collection_selected_slots s WHERE s.batch_id=p_batch
     ) AND NOT EXISTS (
        SELECT FROM public.collection_selected_slots s WHERE s.batch_id=p_batch
          AND NOT EXISTS (SELECT FROM public.collection_jobs taken
                          WHERE taken.batch_id=s.batch_id AND taken.slot=s.slot)
     ) THEN RETURN NULL; END IF;$new$;
BEGIN
 SELECT pg_get_functiondef(p.oid),to_jsonb(p)-'prosrc',encode(sha256(convert_to(p.prosrc,'UTF8')),'hex')
 INTO STRICT definition,attrs,old_digest FROM pg_proc p WHERE p.oid=fn
 AND p.proowner='lab_arena_owner'::regrole AND p.prosecdef AND p.provolatile='v';
 -- Supported with either state of the separately authorized 860 rate cutover and 861 ICP roster.
 SELECT installed INTO expected FROM (VALUES
 ('67d5af9048601e1d374e5bed5e116eb7f157f6e427b779b4c2f57a81c27f611a','15d5bf088d0e7aad47f9573f3e6561880f04f16f123449ca6b3f572fa1aa2079'),
 ('57a8039304e81f160827e19d12794606dc1d77ac8198f472cb9ffba3755dbbca','e9ae3baccb747f47e49e05e6c020c493dba3e99b4e868824d27abbaa242d4151'),
 ('dd85be1f4ee7e7d131a8f7197fb978e44737dcddb40225de758edcc48bafcbfa','3f3815537d5eb0da9397eba545dcfac1367a35f79a2337d036a7478c4ab09f86'),
 ('7df7fedcdf07d6935eb7df0904806eb07f98bdfe0568d7f6f94f8344964d0e0b','e4520f27df4e46a28e1fa121176fe7e38f06b82f993cad60f72709302eeb5d7a')
 ) AS supported(original,installed) WHERE old_digest IN(original,installed);
 IF expected IS NULL THEN RAISE EXCEPTION 'unexpected governed claim implementation'; END IF;
 IF expected=old_digest THEN RETURN; END IF;
 IF cardinality(string_to_array(definition,prior))<>2 THEN RAISE EXCEPTION 'missing native preview guard'; END IF;
 SELECT nspacl,has_schema_privilege('lab_arena_owner','public','CREATE') INTO prior_acl,had_create FROM pg_namespace WHERE nspname='public';
 GRANT CREATE ON SCHEMA public TO lab_arena_owner;
 EXECUTE replace(definition,prior,revised);
 IF NOT had_create THEN REVOKE CREATE ON SCHEMA public FROM lab_arena_owner; END IF;
 IF NOT EXISTS (SELECT FROM pg_proc p WHERE p.oid=fn AND to_jsonb(p)-'prosrc'=attrs
   AND encode(sha256(convert_to(p.prosrc,'UTF8')),'hex')=expected)
 OR (SELECT nspacl FROM pg_namespace WHERE nspname='public') IS DISTINCT FROM prior_acl
 THEN RAISE EXCEPTION 'governed preview body or authority changed'; END IF;
END $patch$;
COMMIT;
