-- Existing workers keep their current global limit. Larger tiers are opt-in.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='4s';
SET LOCAL statement_timeout='30s';
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));

ALTER TABLE public.collection_worker_limit
 DROP CONSTRAINT collection_worker_limit_lanes_check,
 ADD CONSTRAINT collection_worker_limit_lanes_check CHECK(lanes IN (4,16,40,66,128,256,512));

CREATE OR REPLACE FUNCTION public.collection_set_worker_lanes_v1(p_lanes integer) RETURNS integer
LANGUAGE plpgsql SECURITY DEFINER SET search_path=pg_catalog AS $$
DECLARE
 tiers constant integer[]:=ARRAY[4,16,40,66,128,256,512];
 current_limit public.collection_worker_limit;
BEGIN
 PERFORM pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));
 SELECT * INTO STRICT current_limit FROM public.collection_worker_limit WHERE singleton FOR UPDATE;
 IF array_position(tiers,p_lanes) IS NULL THEN RAISE EXCEPTION 'invalid worker tier'; END IF;
 IF p_lanes>current_limit.lanes THEN
  IF array_position(tiers,p_lanes)<>array_position(tiers,current_limit.lanes::integer)+1
   OR EXISTS(SELECT FROM public.collection_route_backoff WHERE unavailable_until>clock_timestamp())
   OR NOT EXISTS(
     SELECT FROM public.collection_governed_jobs anchor JOIN public.collection_jobs a USING(job_id)
      WHERE anchor.tier=current_limit.lanes AND anchor.concurrent_claims=current_limit.lanes
      AND a.created_at>=current_limit.changed_at AND a.status='accepted'
      AND (SELECT count(*) FROM public.collection_governed_jobs peer JOIN public.collection_jobs j USING(job_id)
        WHERE peer.tier=anchor.tier AND j.status='accepted' AND j.price_microusd>0
        AND j.created_at>=current_limit.changed_at AND j.created_at<=a.created_at AND j.finished_at>=a.created_at)>=current_limit.lanes
  ) THEN RAISE EXCEPTION 'prior worker tier lacks a settled overlapping cohort or has a route in backoff'; END IF;
 END IF;
 UPDATE public.collection_worker_limit SET lanes=p_lanes,changed_at=clock_timestamp() WHERE singleton AND lanes<>p_lanes;
 RETURN p_lanes;
END $$;
COMMIT;
