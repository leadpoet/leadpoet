-- The 1,024-job cutoff protected the old history scan. Migration 831 replaced
-- that scan with indexed original costs, including holds from renewed grants.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='4s';
SET LOCAL statement_timeout='25s';
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));

DO $migrate$
DECLARE
 fn regprocedure:='public.collection_clipped_signed_room_v1(uuid,bigint,uuid)'::regprocedure;
 old_threshold text:=$condition$IF p_provider_room>0 AND EXISTS (
    SELECT FROM public.collection_jobs WHERE openrouter_key_id=p_key OFFSET 1023 LIMIT 1
 ) THEN$condition$;
 original text; definition text; attributes jsonb;
BEGIN
 SELECT f.prosrc,pg_get_functiondef(fn),to_jsonb(f)-'prosrc' INTO STRICT original,definition,attributes
 FROM pg_proc f WHERE f.oid=fn AND f.proowner='lab_arena_owner'::regrole AND NOT f.prosecdef AND f.provolatile='s';
 IF encode(sha256(convert_to(original,'UTF8')),'hex')='5fff956fac774004f373452653c5a473bbb844ce4da15cac65c5ade38505e466' THEN RETURN; END IF;
 IF encode(sha256(convert_to(original,'UTF8')),'hex')<>'5ae17cb4f3d52a6600fe43d2d5822b6a92c60ac188265ea99484d76fd1036b08'
    OR cardinality(string_to_array(original,old_threshold))<>2 THEN
   RAISE EXCEPTION 'unexpected indexed signed-room proof';
 END IF;
 EXECUTE replace(definition,original,replace(original,old_threshold,'IF p_provider_room>0 THEN'));
 IF NOT EXISTS (SELECT FROM pg_proc f WHERE f.oid=fn AND to_jsonb(f)-'prosrc'=attributes
       AND encode(sha256(convert_to(f.prosrc,'UTF8')),'hex')='5fff956fac774004f373452653c5a473bbb844ce4da15cac65c5ade38505e466') THEN
   RAISE EXCEPTION 'signed-room proof or authority changed';
 END IF;
END $migrate$;
COMMIT;
