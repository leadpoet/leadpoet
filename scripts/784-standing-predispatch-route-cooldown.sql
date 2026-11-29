-- Keep the existing throttle and paid request identity. Expose its expiry only
-- to the authenticated owner of a still-live lease that has made no reservation.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='45s';
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));
DO $patch$
DECLARE
 f regprocedure:='public.collection_reserve_call_v1(uuid,text,text,text,text,bigint)'::regprocedure;
 body text; prior jsonb; acl aclitem[]; had_create boolean;
 marker text:=$old$ IF p_provider='openrouter' AND EXISTS(
   SELECT FROM public.collection_governed_jobs a JOIN public.collection_route_backoff h USING(model,route)
   WHERE a.job_id=p_job AND h.unavailable_until>clock_timestamp()
 ) THEN RETURN jsonb_build_object('status','route_backoff'); END IF;$old$;
BEGIN
 SELECT nspacl,has_schema_privilege('lab_arena_owner','public','CREATE') INTO acl,had_create FROM pg_namespace WHERE nspname='public';
 GRANT CREATE ON SCHEMA public TO lab_arena_owner;
 SELECT pg_get_functiondef(p.oid),to_jsonb(p)-'prosrc' INTO STRICT body,prior FROM pg_proc p
 WHERE p.oid=f AND p.prosecdef AND p.proowner='lab_arena_owner'::regrole;
 IF cardinality(string_to_array(body,marker))<>2 THEN RAISE EXCEPTION 'unexpected collection reservation guard'; END IF;
 EXECUTE replace(body,marker,$new$
 IF p_provider='openrouter' THEN
   DECLARE wait_seconds integer;
   BEGIN
     SELECT greatest(1,ceil(extract(epoch FROM h.unavailable_until-clock_timestamp()))::integer)
            + mod(abs(hashtext(p_job::text||p_request)::bigint),5)::integer INTO wait_seconds
       FROM public.collection_governed_jobs a JOIN public.collection_route_backoff h USING(model,route)
       WHERE a.job_id=p_job AND h.unavailable_until>clock_timestamp();
     IF FOUND THEN
       IF j.lease_expires_at>clock_timestamp()+make_interval(secs=>wait_seconds+1) THEN
         RETURN jsonb_build_object('status','route_backoff','retry_after_seconds',wait_seconds);
       END IF;
       RETURN jsonb_build_object('status','route_backoff');
     END IF;
   END;
 END IF;$new$);
 IF (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid=f) IS DISTINCT FROM prior THEN RAISE EXCEPTION 'reservation authority changed'; END IF;
 IF NOT had_create THEN REVOKE CREATE ON SCHEMA public FROM lab_arena_owner; END IF;
 IF (SELECT nspacl FROM pg_namespace WHERE nspname='public') IS DISTINCT FROM acl THEN RAISE EXCEPTION 'schema privileges changed'; END IF;
END $patch$;
COMMIT;
