-- An uncommitted standing-key replacement can make the allocator skip the old
-- row before its query can see the replacement. Share the existing claim lock.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';

DO $migration$
DECLARE
 fn regprocedure := 'public.collection_register_v1(uuid,text,text,text,jsonb,bigint,jsonb,jsonb)'::regprocedure;
 definition text;
 attributes jsonb;
 marker text := $old$ PERFORM pg_advisory_xact_lock(hashtextextended('collection_registration:' || p_hotkey || ':' || p_mode,0));$old$;
 prefix text := $new$ IF p_mode='live' AND p_consent#>>'{body,task_scope}'='sales_sandbox'
    AND p_consent->'body' ? 'replaces_registration_id' THEN
  PERFORM pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));
 END IF;
$new$;
BEGIN
 SELECT pg_get_functiondef(fn),to_jsonb(p)-'prosrc' INTO STRICT definition,attributes
 FROM pg_proc p WHERE p.oid=fn AND p.prosecdef AND p.proowner='lab_arena_owner'::regrole;
 IF cardinality(string_to_array(definition,marker))<>2 OR position(prefix IN definition)>0
    OR position('replacement_id uuid' IN definition)=0 THEN
  RAISE EXCEPTION '800 unexpected standing registration function';
 END IF;
 EXECUTE replace(definition,marker,prefix || marker);
 IF (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid=fn) IS DISTINCT FROM attributes THEN
  RAISE EXCEPTION '800 changed registration authority';
 END IF;
END $migration$;
COMMIT;
