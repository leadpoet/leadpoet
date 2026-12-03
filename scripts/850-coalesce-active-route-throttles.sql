-- Many already-dispatched requests can return 429 together. Preserve the current
-- hold for those unscheduled failures. Escalate the next attempt after expiry,
-- and always honor an explicit provider wait. Billing and reservations are separate.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='4s';
SET LOCAL statement_timeout='25s';

DO $migration$
DECLARE
 fn regprocedure:='public.collection_route_backoff_v1(text,text,integer)'::regprocedure;
 definition text; source_hash text; attributes jsonb; arguments text;
 previous constant text:='6928ec999dfeec12c08c87389a8487bc5f83b9dccd2a63fa17e0bb6442568031';
 updated constant text:='e025e49eedc18152009e31ddb0896e0b4658fdc59976e8234eba5df56cae5310';
BEGIN
 SELECT pg_get_functiondef(f.oid),encode(sha256(convert_to(f.prosrc,'UTF8')),'hex'),to_jsonb(f)-ARRAY['prosrc','proargdefaults'],pg_get_function_arguments(f.oid)
 INTO STRICT definition,source_hash,attributes,arguments FROM pg_proc f
 WHERE f.oid=fn AND f.proowner='lab_arena_owner'::regrole AND f.prosecdef
   AND f.provolatile='v' AND f.proconfig=ARRAY['search_path=pg_catalog'];
 IF source_hash=updated THEN RETURN; END IF;
 IF source_hash<>previous THEN RAISE EXCEPTION 'unexpected route cooldown function'; END IF;
 EXECUTE replace(definition,$old$ RETURNING unavailable_until INTO stamp;$old$,$new$ WHERE p_wait>0 OR h.unavailable_until<=stamp
 RETURNING unavailable_until INTO stamp;
 IF NOT FOUND THEN
   SELECT h.unavailable_until INTO STRICT stamp FROM public.collection_route_backoff h
   WHERE h.model=p_model AND h.route=p_route;
 END IF;$new$);
 IF NOT EXISTS (SELECT FROM pg_proc f WHERE f.oid=fn AND to_jsonb(f)-ARRAY['prosrc','proargdefaults']=attributes
   AND pg_get_function_arguments(f.oid)=arguments
   AND encode(sha256(convert_to(f.prosrc,'UTF8')),'hex')=updated) THEN
   RAISE EXCEPTION 'route cooldown source or permissions differ';
 END IF;
END $migration$;
COMMIT;
