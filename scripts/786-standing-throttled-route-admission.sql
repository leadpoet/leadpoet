-- While a recently throttled provider recovers, let successful ordinary work
-- reopen its concurrency. Existing leases, frozen slots and cost holds stay intact.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='30s';
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));
DO $ramp$
DECLARE f regprocedure:='public.collection_governed_claim_v1(uuid,text,text,text,text,jsonb,jsonb,jsonb,jsonb,text,text,bigint,jsonb)'::regprocedure;
 body text; original jsonb;
 selector text:='SELECT candidate.slot INTO n FROM generate_series(0,jsonb_array_length(p_models)-1) AS candidate(slot)';
 check_route text:=$old$AND NOT EXISTS(SELECT FROM public.collection_route_backoff h WHERE h.model=p_models->>candidate.slot AND h.route=p_routes->>(p_models->>candidate.slot)
                     AND h.unavailable_until>clock_timestamp())$old$;
BEGIN
 SELECT pg_get_functiondef(p.oid),to_jsonb(p)-'prosrc' INTO STRICT body,original FROM pg_proc p
 WHERE p.oid=f AND p.proowner='lab_arena_owner'::regrole AND p.prosecdef;
 IF cardinality(string_to_array(body,selector))<>2 OR cardinality(string_to_array(body,check_route))<>2
 THEN RAISE EXCEPTION 'unexpected standing route admission predecessor'; END IF;
 body:=replace(body,selector,$new$WITH held_routes AS MATERIALIZED (
       SELECT h.model FROM public.collection_route_backoff h
       WHERE p_routes->>h.model=h.route AND h.unavailable_until>clock_timestamp()-interval '15 minutes'
       AND CASE WHEN h.unavailable_until>clock_timestamp() THEN true
                ELSE (SELECT count(*) FROM public.collection_jobs current_job
                      JOIN public.collection_governed_jobs a USING(job_id)
                      WHERE current_job.mode='live' AND current_job.status='running' AND a.model=h.model AND a.route=h.route)
                   > (SELECT count(*) FROM (
                        SELECT FROM public.collection_jobs finished JOIN public.collection_governed_jobs a USING(job_id)
                        WHERE finished.mode='live' AND finished.status='accepted' AND finished.price_microusd>0
                          AND finished.accepted_epoch BETWEEN p_epoch-1 AND p_epoch
                          AND finished.created_at>=h.unavailable_until AND a.model=h.model AND a.route=h.route
                        LIMIT tier_count
                      ) proven)
           END
     )
     $new$||selector);
 EXECUTE replace(body,check_route,'AND NOT EXISTS(SELECT FROM held_routes h WHERE h.model=p_models->>candidate.slot)');
 IF (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid=f) IS DISTINCT FROM original
 THEN RAISE EXCEPTION 'standing route admission changed function authority'; END IF;
END $ramp$;
COMMIT;
