-- Let a standing Flash draw use its reviewed successor route as well as the original.
-- particle-ai/us/flex drops an optional nested array from tool arguments, so P7 posts
-- arrive without their registrations list. New standing packs pin cohere/fp8 (see
-- STANDING_SUCCESSOR_TAGS); registered Particle packs stay claimable unchanged. Any other
-- route string still cannot claim a Flash draw. The park flag and a cooldown on either
-- route keep parking every Flash draw, as migration 810 does for the original route.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='45s';
SELECT pg_advisory_xact_lock(hashtextextended('lab-arena-claim-control',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));

CREATE TEMP TABLE successor_schema_947 ON COMMIT DROP AS
 SELECT nspacl,has_schema_privilege('lab_arena_owner','public','CREATE') had_create
 FROM pg_namespace WHERE nspname='public';
GRANT CREATE ON SCHEMA public TO lab_arena_owner;

DO $patch$
DECLARE
 f regprocedure; marker text; replacement text; definition text; attrs jsonb;
BEGIN
 FOR f,marker,replacement IN VALUES
 ('public.collection_unavailable_flash_v1()'::regprocedure,
  $old$WHERE model='deepseek/deepseek-v4.1-flash-1017' AND route='particle-ai/us/flex'$old$,
  $new$WHERE model='deepseek/deepseek-v4.1-flash-1017' AND route IN ('particle-ai/us/flex','cohere/fp8')$new$),
 ('public.collection_governed_claim_v1(uuid,text,text,text,text,jsonb,jsonb,jsonb,jsonb,text,text,bigint,jsonb)'::regprocedure,
  $old$OR (p_routes->>'deepseek/deepseek-v4.1-flash-1017' = 'particle-ai/us/flex'$old$,
  $new$OR (p_routes->>'deepseek/deepseek-v4.1-flash-1017' IN ('particle-ai/us/flex','cohere/fp8')$new$)
 LOOP
   SELECT pg_get_functiondef(f),to_jsonb(p)-'prosrc' INTO STRICT definition,attrs
   FROM pg_proc p WHERE p.oid=f AND p.proowner='lab_arena_owner'::regrole;
   IF cardinality(string_to_array(definition,replacement))=2
      AND cardinality(string_to_array(definition,marker))=1 THEN
     CONTINUE;
   END IF;
   IF cardinality(string_to_array(definition,marker))<>2 OR strpos(definition,'cohere/fp8')>0 THEN
     RAISE EXCEPTION '947 unexpected standing Flash route filter in %',f;
   END IF;
   EXECUTE replace(definition,marker,replacement);
   IF (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid=f) IS DISTINCT FROM attrs THEN
     RAISE EXCEPTION '947 changed function authority for %',f;
   END IF;
 END LOOP;
 IF NOT (SELECT had_create FROM pg_temp.successor_schema_947) THEN REVOKE CREATE ON SCHEMA public FROM lab_arena_owner; END IF;
 IF (SELECT nspacl FROM pg_namespace WHERE nspname='public') IS DISTINCT FROM (SELECT nspacl FROM pg_temp.successor_schema_947) THEN
   RAISE EXCEPTION 'public schema privileges changed';
 END IF;
END $patch$;
COMMIT;
